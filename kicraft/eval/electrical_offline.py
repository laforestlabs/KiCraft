"""Irreversible Linux guard for single-use electrical evaluation processes."""

from __future__ import annotations

import ctypes as c
import os
import sys
import threading


class OfflineViolation(BaseException):
    """Do not let retry/fail-open exception handlers consume a forbidden call."""


def isolate() -> None:
    if threading.active_count() != 1:
        raise RuntimeError("install offline guard before starting workers")
    # Kill even native clients and descendants, including when a Python
    # provider swallows exceptions. No evaluator needs to create a socket.
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [c.c_void_p]
    lib.seccomp_release.restype = None
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("seccomp unavailable")
    try:
        # libc and KiCad probe local desktop/name-service sockets. Refuse
        # those locally (no connection); kill any network socket attempt.
        class Comparison(c.Structure):
            _fields_ = [("arg", c.c_uint), ("op", c.c_int), ("a", c.c_uint64), ("b", c.c_uint64)]

        import errno
        import socket

        lib.seccomp_rule_add_array.argtypes = [
            c.c_void_p,
            c.c_uint32,
            c.c_int,
            c.c_uint,
            c.POINTER(Comparison),
        ]
        number = lib.seccomp_syscall_resolve_name(b"socket")
        for op, action in ((4, 0x00050000 | errno.EACCES), (1, 0x80000000)):  # EQ, NE
            condition = Comparison(0, op, socket.AF_UNIX, 0)
            if number < 0 or lib.seccomp_rule_add_array(
                context, action, number, 1, c.byref(condition)
            ):
                raise RuntimeError("cannot prohibit network sockets")
        for syscall in (
            b"connect",
            b"sendto",
            b"sendmsg",
            b"sendmmsg",
            b"io_uring_setup",
        ):
            number = lib.seccomp_syscall_resolve_name(syscall)
            if number < 0 or lib.seccomp_rule_add(context, 0x80000000, number, 0):
                raise RuntimeError(f"cannot forbid {syscall!r}")
        if lib.seccomp_load(context):
            raise RuntimeError("cannot install network filter")
    finally:
        lib.seccomp_release(context)

    def deny(event, args):
        if event.startswith("socket.") and event != "socket.gethostname":
            raise OfflineViolation(event)

    sys.addaudithook(deny)
    # urllib3 otherwise probes IPv6 by opening a loopback socket on import.
    socket.has_ipv6 = False
    dispatch = {
        "call_stage_provider",
        "chat",
        "chat_with_tools",
        "audit_architecture",
        "run_serialization_recovery",
        "jev_decider",
        "_open_stream",
        "make_client",
    }

    def profile(frame, event, arg):
        if event == "call" and frame.f_code.co_name in dispatch:
            raise OfflineViolation(frame.f_code.co_name)

    sys.setprofile(profile)
    threading.setprofile(profile)
    os.environ["KICRAFT_LLM_MODE"] = "offline"
