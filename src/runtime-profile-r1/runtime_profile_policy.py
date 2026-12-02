"""Bound OpenCV threads without changing scene, control budget, or policy inputs."""

import json
import cv2
import torch


def configure():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({'event': 'policy_runtime_profile', 'opencv_threads': cv2.getNumThreads(),
                      'torch_threads': torch.get_num_threads()}), flush=True)


def make_target():
    configure()
    from precontact_target_policy import make_candidate
    return make_candidate()


def make_target_baseline():
    configure()
    from alternate_course_policy import make_candidate
    return make_candidate()


def make_source():
    configure()
    from small_grid_policy import make_candidate
    return make_candidate()


def make_source_baseline():
    configure()
    from small_grid_policy import make_baseline
    return make_baseline()
