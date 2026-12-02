"""Keep the first three requests unchanged and move only the final five-cookie request."""

from alternate_last_source import choose_alternative, install_alternative


class Controller:
    batch_sizes = [5, 5, 5, 5]
    batch_index = 0
    source_column = 2
    total_steps = 0
    stage = "SELECT"

    def __init__(self):
        self.batch_ledger = [{"planned_indices": list(range(20 + i * 5, 25 + i * 5))} for i in range(4)]

    def perception_request(self):
        ids = list(self.batch_ledger[self.batch_index]["planned_indices"])
        return {"source_column": self.source_column, "source_start_index": self.batch_index * 5,
                "planned_indices": ids, "requested_indices": ids, "target_column": self.batch_index // 2}


def main():
    row = {"column": 3, "start": 0, "indices": list(range(40, 45)), "state": "present",
           "confidence": 0.7, "count_interval": [5, 5]}
    assert choose_alternative(2, [row]) == row
    assert choose_alternative(3, [row]) is None
    assert choose_alternative(2, [{**row, "count_interval": [0, 5]}]) is None
    original = Controller()
    requests = []
    for batch in range(3):
        original.batch_index = batch
        requests.append(original.perception_request())
    control = Controller()
    assert install_alternative(control, row)
    for batch in range(3):
        control.batch_index = batch
        assert control.perception_request() == requests[batch]
    control.batch_index = 3
    request = control.perception_request()
    assert request["source_column"] == 3 and request["source_start_index"] == 0
    assert request["planned_indices"] == list(range(40, 45))
    assert request["requested_indices"] == list(range(40, 45))
    assert request["target_column"] == 1
    print("Final-source retargeting and unchanged-prefix checks passed")


if __name__ == "__main__":
    main()
