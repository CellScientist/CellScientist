import unittest

from ai_scientist.treesearch.journal import Journal, Node


class JournalOptionalPlotsTest(unittest.TestCase):
    def test_real_data_node_without_plot_review_is_still_good(self):
        node = Node(is_buggy=False, is_buggy_plots=None)
        journal = Journal(nodes=[node])

        self.assertEqual(journal.good_nodes, [node])

    def test_explicit_plot_failure_remains_excluded(self):
        node = Node(is_buggy=False, is_buggy_plots=True)
        journal = Journal(nodes=[node])

        self.assertEqual(journal.good_nodes, [])


if __name__ == "__main__":
    unittest.main()
