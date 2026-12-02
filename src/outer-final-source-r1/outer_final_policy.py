"""Test a publicly visible outer window when no alternate interior window exists."""

import alternate_course_policy
from alternate_last_source import choose_alternative as choose_interior
from seeding_policy import make_x


def choose_visible_alternative(original_column, readings):
    interior = choose_interior(original_column, readings)
    if interior is not None:
        return interior
    outer = [row for row in readings if row['column'] in (1, 4)
             and row['column'] != original_column and row['start'] == 0
             and row['state'] == 'present' and row['count_interval'] == [5, 5]
             and row['confidence'] >= .65 and len(row['indices']) == 5]
    return max(outer, key=lambda row: row['confidence']) if outer else None


def make_candidate():
    alternate_course_policy.choose_alternative = choose_visible_alternative
    return make_x()
