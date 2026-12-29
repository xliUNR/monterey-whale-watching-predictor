import unittest
from datetime import date, timedelta

import numpy as np

from recent_features import feature_blocks, prepare_block


class FeatureTests(unittest.TestCase):
    def test_history_ignores_target_and_unreported_days(self):
        day = date(2024, 3, 1)
        yesterday = day - timedelta(days=1)
        reports = {day: {"orca"}, yesterday: {"gray whale"},
                   day - timedelta(days=7): {"orca"}, day - timedelta(days=8): {"orca"}}
        ocean = ({day: 25, yesterday: 13, day - timedelta(days=8): 12}, {yesterday: 33})
        recent, buoy = feature_blocks(day, "orca", reports, ocean)
        self.assertEqual(recent, [0, 2, 0.5, 0.5, 0])
        self.assertEqual(buoy, [13, 1, 33])
        del reports[yesterday]
        recent, _ = feature_blocks(day, "orca", reports, ocean)
        self.assertTrue(np.isnan(recent[0]))
        self.assertEqual(recent[1:3], [1, 1])

    def test_training_only_scaling_and_missing_flags(self):
        train = np.array([[10, np.nan], [14, np.nan]])
        test = np.array([[16, np.nan], [np.nan, 1]])
        a, b = prepare_block(train, test)
        np.testing.assert_array_equal(a, [[-1, 0, 0, 1], [1, 0, 0, 1]])
        np.testing.assert_array_equal(b, [[2, 0, 0, 1], [0, 1, 1, 0]])

    def test_other_species_without_duplicate_rate(self):
        day = date(2025, 1, 1)
        reports = {date(2024, 12, 31): {"gray whale"}}
        recent, _ = feature_blocks(day, "gray whale", reports, ({}, {}))
        self.assertEqual(recent, [1, 1, 1, 0])
