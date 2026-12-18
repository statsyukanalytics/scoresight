import unittest

from studio.scoreboard.clock_repair import repair


def rows(*readings, period=3):
    """(video seconds, clock seconds or None when unreadable)."""
    return [dict(video_seconds=str(t), clock_seconds='' if c is None else str(c), period='' if c is None else str(period),
                 valid=str(c is not None), transition='continuous' if c is not None else 'unreadable') for t, c in readings]


def clocks(fixed):
    return [float(r['clock_seconds']) if r['valid'] == 'True' else None for r in fixed]


class ClockRepairTests(unittest.TestCase):
    def test_running_clock_is_counted_across_misreads_and_missing_readings(self):
        # 15:35 running down, with 5 read as 9 for two seconds and two frames unreadable.
        seen = [(0, 937), (1, 936), (2, 935), (3, 934), (4, 1173), (5, 1172), (6, None), (7, None), (8, 929), (9, 928)]
        fixed, stats = repair(rows(*seen))
        self.assertEqual(clocks(fixed), [937, 936, 935, 934, 933, 932, 931, 930, 929, 928])
        self.assertEqual([r['transition'] for r in fixed[4:8]], ['corrected', 'corrected', 'filled', 'filled'])
        self.assertEqual(stats, {'corrected_readings': 2, 'filled_readings': 2, 'dropped_readings': 0})

    def test_stopped_clock_is_not_filled_and_a_replay_of_earlier_play_is_kept(self):
        seen = [(0, 600), (1, 600), (2, None), (3, 640), (4, 639), (5, None), (6, 600), (7, 600)]
        fixed, stats = repair(rows(*seen))
        self.assertEqual(clocks(fixed), [600, 600, None, 640, 639, None, 600, 600])
        self.assertEqual(sum(stats.values()), 0)

    def test_stopped_clock_drops_a_time_the_game_could_not_have_reached(self):
        # Stopped at 16:57 and read as 14:57.
        seen = [(0, 1017), (1, 1017), (2, 897), (3, 897), (4, 1017), (5, 1017), (6, 1017)]
        fixed, stats = repair(rows(*seen))
        self.assertEqual(clocks(fixed), [1017, 1017, None, None, 1017, 1017, 1017])
        self.assertEqual(stats['dropped_readings'], 2)

    def test_time_put_back_on_the_clock_keeps_the_readings_before_it(self):
        seen = [(0, 402), (.5, 402), (1, 401), (1.5, 401), (2, 400), (2.5, 400), (3, 402), (3.5, 402), (4, 402), (4.5, 402),
                (5, 402), (5.5, 402), (6, 402), (6.5, 402)]
        fixed, stats = repair(rows(*seen))
        self.assertEqual(clocks(fixed), [c for _, c in seen])
        self.assertEqual(sum(stats.values()), 0)

    def test_long_gaps_and_other_periods_are_left_alone(self):
        seen = rows((0, 900), (200, 700)) + rows((201, 1200), (202, None), (204, 1197), period=2)
        fixed, stats = repair(seen)
        self.assertEqual(clocks(fixed), [900, 700, 1200, 1199, 1197])
        self.assertEqual(stats['filled_readings'], 1)


if __name__ == '__main__':
    unittest.main()
