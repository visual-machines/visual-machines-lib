# The Models list and the model files must not drift apart.
import unittest
from machine import Machine, Models


class ModelsList(unittest.TestCase):
    def test_every_file_is_listed(self):
        self.assertEqual(sorted(m.value for m in Models), Machine.ready_made())

    def test_every_model_loads_by_member_and_by_name(self):
        for model in Models:
            self.assertEqual(Machine.load(model).kind, Machine.load(model.value).kind)
