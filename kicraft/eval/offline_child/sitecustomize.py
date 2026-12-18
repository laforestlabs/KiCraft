"""For Python descendants of the seccomp-guarded evaluator only.

An exec inherits the kernel filter but resets Python's socket.has_ipv6.
Keep urllib3 from probing loopback during imports. This is not a sandbox.
"""
import os
import socket

if os.environ.get('KICRAFT_LLM_MODE') == 'offline':
    socket.has_ipv6 = False
