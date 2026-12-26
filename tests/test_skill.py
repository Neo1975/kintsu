"""La skill di Claude Code deve usare comandi che il programma accetta."""

import re
import shlex
import unittest
from pathlib import Path

from meshclean.cli.main import build_parser

SKILL = Path(__file__).parents[1] / ".claude" / "skills" / "meshclean" / "SKILL.md"


class SkillTest(unittest.TestCase):
    def test_commands_are_accepted(self):
        text = SKILL.read_text(encoding="utf-8")
        commands = re.findall(r"python -m meshclean ([^`\n]+)", text)
        self.assertGreater(len(commands), 3)
        for command in commands:
            with self.subTest(command):
                build_parser().parse_args(shlex.split(command.replace("\\", "/")))

    def test_header(self):
        _, header, body = SKILL.read_text(encoding="utf-8").split("---\n", 2)
        fields = dict(line.split(": ", 1) for line in header.splitlines())
        self.assertEqual(fields["name"], SKILL.parent.name)
        self.assertLess(len(fields["description"]), 1024)
        self.assertLess(len(body.splitlines()), 500)


if __name__ == "__main__":
    unittest.main()
