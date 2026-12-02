"""Handle signed potential returns, including loss of previously placed cookies."""
import copy

import torch


def update(model, features, actions, old_logp, old_values, returns, *,
           advantages=None, epochs=4, batch_size=64, learning_rate=3e-4, seed=62850):
    n = len(features)
    vectors = [actions, old_logp, old_values, returns]
    if (features.shape != (n, 20) or n < 2 or actions.dtype != torch.long
            or any(t.shape != (n,) for t in vectors)
            or actions.min() < 0 or actions.max() >= 5):
        raise ValueError("Malformed grouped on-policy tensors")
    if not all(torch.isfinite(t).all() for t in [features, *vectors]):
        raise ValueError("Nonfinite training data")
    if returns.min() < -.32501 or returns.max() > 1.25001:
        raise ValueError("Reward outside the bounded process scale")
    train_critic = advantages is None
    if train_critic:
        advantage = returns - old_values
        advantage = advantage - advantage.mean()
    else:
        if advantages.shape != (n,) or not torch.isfinite(advantages).all():
            raise ValueError("Invalid leave-one-out advantages")
        advantage = advantages.detach()
    # Do not turn tiny same-group timing differences into unit-sized preferences.
    advantage = advantage / max(float(advantage.std(unbiased=False)), .05)
    if float(advantage.abs().max()) < 1e-8:
        raise ValueError("No informative advantages")
    model.train()
    with torch.no_grad():
        logits, value = model(features)
        old_log_all = logits.log_softmax(-1)
        actual = old_log_all.gather(1, actions[:, None]).squeeze(-1)
        if (not torch.allclose(actual, old_logp, atol=1e-5, rtol=0)
                or not torch.allclose(value, old_values, atol=1e-5, rtol=0)):
            raise ValueError("Behavior weights do not reproduce stored decisions")
        old_probability = old_log_all.exp()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    history = []
    stopped = False

    def kl():
        with torch.no_grad():
            current = model(features)[0].log_softmax(-1)
            return float((old_probability * (old_log_all - current)).sum(-1).mean())

    for epoch in range(epochs):
        for indices in torch.randperm(n, generator=generator).split(batch_size):
            logits, value = model(features[indices])
            log_all = logits.log_softmax(-1)
            logp = log_all.gather(1, actions[indices, None]).squeeze(-1)
            ratio = (logp - old_logp[indices]).exp()
            policy_loss = -torch.minimum(ratio * advantage[indices],
                                         ratio.clamp(.8, 1.2) * advantage[indices]).mean()
            value_loss = ((value - returns[indices]).square().mean()
                          if train_critic else torch.zeros(()))
            probability = log_all.exp()
            entropy = -(probability * log_all).sum(-1).mean()
            prior_kl = (probability * (log_all + torch.log(torch.tensor(5.)))).sum(-1).mean()
            loss = policy_loss + .5 * value_loss - .01 * entropy + .02 * prior_kl
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite optimizer loss")
            before = copy.deepcopy(model.state_dict())
            old_optimizer = copy.deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            if kl() > .02:
                model.load_state_dict(before)
                optimizer.load_state_dict(old_optimizer)
                stopped = True
                break
            history.append({"epoch": epoch + 1, "policy_loss": float(policy_loss.detach()),
                            "value_loss": float(value_loss.detach()),
                            "entropy": float(entropy.detach())})
        if stopped:
            break
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite actor parameters")
    return {"updates": len(history), "exact_behavior_kl": kl(), "train_critic": train_critic,
            "early_stopped_kl": stopped, "history": history,
            "advantage_std_floor": .05}, optimizer.state_dict()
