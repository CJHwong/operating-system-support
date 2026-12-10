import unittest
from unittest.mock import patch

from oss import CommandApprover, SandboxMode, create_sandbox


class CommandApprovalTests(unittest.TestCase):
    def test_requires_fresh_confirmation_for_a_repeated_shell_command(self):
        approver = CommandApprover(quiet=True)
        with patch('builtins.input', side_effect=['y', 'n']) as prompt:
            self.assertTrue(approver.confirm_command())
            self.assertFalse(approver.confirm_command())
        self.assertEqual(prompt.call_count, 2)


class MontySandboxTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = create_sandbox(SandboxMode.MONTY)

    def test_executes_python(self):
        self.assertEqual(self.sandbox.execute('print(6 * 7)'), {'output': '42'})

    def test_calls_host_function(self):
        self.assertEqual(self.sandbox.execute('math_sqrt(81)'), {'output': '9.0'})

    def test_reports_runtime_error(self):
        result = self.sandbox.execute('1 / 0')
        self.assertIn('Sandbox runtime error:', result['error'])
        self.assertIn('ZeroDivisionError', result['error'])

    def test_reports_parse_error(self):
        result = self.sandbox.execute('if')
        self.assertIn('Sandbox parse error:', result['error'])


class PythonSandboxTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = create_sandbox(SandboxMode.NONE)

    def test_executes_python(self):
        self.assertEqual(self.sandbox.execute('print(6 * 7)'), {'output': '42\n'})

    def test_reports_runtime_error(self):
        self.assertEqual(self.sandbox.execute('raise ValueError("expected")'), {'error': 'expected', 'output': ''})


if __name__ == '__main__':
    unittest.main()
