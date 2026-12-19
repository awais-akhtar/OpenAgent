"""Keep the preview account away from the network and from services on this computer.

Windows Firewall does not filter connections to this computer, and its rule for
the preview account only matches while that account is *enabled* in a program's
access token. A program may give up its own account (a "deny-only" token) and
start a child that way, which a condition naming the account in an allow entry no
longer matches. So the block is written directly into the Windows Filtering
Platform the other way round. For each connection, the first match decides:

1. permit the owner and the Windows service accounts;
2. permit any token that passes a descriptor which *denies* the preview account
   (a deny entry matches the account whether it is enabled or deny-only);
3. otherwise refuse connections to this computer, except to the ports development
   servers use, and every connection to or from anywhere else.

A "permit" here only means that these filters do not object: Windows Firewall and
other products still apply theirs. The first step keeps the owner's own traffic
independent of the second.

A program that listens on one of the open ports, or on a port Windows hands out
on request (49152 and above, which language runtimes need to talk to
themselves), stays reachable.

Adding and removing the filters needs administrator rights. They persist across
restarts. ``trial`` adds a temporary copy that Windows removes by itself when the
adding process ends, however it ends.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import re
import uuid

# Loopback ports a preview may connect to; every other port is refused.
OPEN_PORTS: tuple[tuple[int, int], ...] = (
    (3000, 3299),
    (4000, 4399),
    (5000, 5002),
    (5100, 5299),
    (8000, 8099),
    (49152, 65535),
)

SUBLAYER = uuid.UUID("6f9a1d2e-7c44-4d0b-9a53-0f3b8c21a7e1")
TRIAL_SUBLAYER = uuid.UUID("6f9a1d2e-7c44-4d0b-9a53-0f3b8c21a7f1")
# Filters of earlier versions, which a deny-only token escaped; removed with the others.
_RETIRED_FILTERS = (
    uuid.UUID("6f9a1d2e-7c44-4d0b-9a53-0f3b8c21a7e4"),
    uuid.UUID("6f9a1d2e-7c44-4d0b-9a53-0f3b8c21a7e6"),
)
# Outgoing connections, then incoming ones, each over IPv4 and IPv6.
CONNECT_LAYERS = (
    uuid.UUID("c38d57d1-05a7-4c33-904f-7fbceee60e82"),
    uuid.UUID("4a72393b-319f-44bc-84c3-ba54dcb3b6b4"),
)
ACCEPT_LAYERS = (
    uuid.UUID("e1cd9fe7-f4b5-4273-96c0-592e487b8650"),
    uuid.UUID("a3b42c97-9f04-4672-b87e-cee9c483257f"),
)
_CONDITION_USER = uuid.UUID("af043a0a-b34d-4f86-979c-c90371af6e66")
_CONDITION_FLAGS = uuid.UUID("632ce23b-5167-435c-86d7-e903684aa80c")
_CONDITION_REMOTE_PORT = uuid.UUID("c35a604d-d22b-4e1a-91b4-68f674ee674b")
_TITLE = "OpenAgent CodeQ preview - local services"

_UINT8, _UINT16, _UINT32, _SECURITY_DESCRIPTOR, _RANGE = 1, 2, 3, 14, 0x102
_MATCH_EQUAL, _MATCH_RANGE, _MATCH_FLAGS_ALL_SET, _MATCH_FLAGS_NONE_SET = 0, 5, 6, 8
_ACTION_BLOCK, _ACTION_PERMIT = 0x1001, 0x1002
_PERSISTENT = 0x1
_DYNAMIC_SESSION = 0x1
# The highest weight, so that another product's filters cannot take precedence.
_SUBLAYER_WEIGHT = 0xFFFF
# Order inside the sublayer: the first filter that matches decides.
_WEIGHTS = {"owners": 15, "others": 14, "local": 1, "outside": 1}
_IS_LOOPBACK = 0x1
_AUTHENTICATION_WINNT = 10
_NOT_FOUND = {
    0x80320003,
    0x80320007,
}  # FWP_E_FILTER_NOT_FOUND, FWP_E_SUBLAYER_NOT_FOUND
_ACCOUNT_SID = re.compile(r"^S-1-(5-21|12-1)(-\d+){4}$")
# Allowed besides accounts: what someone else's AppContainer or restricted program
# must also pass. None of these lets a token past a missing or denied account.
_CONTAINED = "(A;;CC;;;AC)(A;;CC;;;S-1-15-2-2)(A;;CC;;;S-1-0-0)(A;;CC;;;RC)"


# Neither descriptor may carry an integrity label: Windows refuses such a filter
# condition as unsupported.
def owner_descriptor(owner: str) -> str:
    """Passed only by tokens holding the owner or a Windows service account, enabled."""
    accounts = "".join(f"(A;;CC;;;{who})" for who in (owner, "SY", "LS", "NS"))
    return f"O:LSD:{accounts}{_CONTAINED}"


def others_descriptor(sid: str) -> str:
    """Refuses every token carrying ``sid``, enabled or deny-only, and the anonymous account."""
    return f"O:LSD:(D;;CC;;;{sid})(D;;CC;;;AN)(A;;CC;;;WD){_CONTAINED}"


def blocked_ports(
    open_ports: tuple[tuple[int, int], ...] = OPEN_PORTS,
) -> list[tuple[int, int]]:
    """The inclusive port ranges between the open ones."""
    blocked, first = [], 1
    for low, high in sorted(open_ports):
        if low > first:
            blocked.append((first, low - 1))
        first = max(first, high + 1)
    if first <= 65535:
        blocked.append((first, 65535))
    return blocked


class Guid(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 16)]

    @classmethod
    def of(cls, value: uuid.UUID) -> "Guid":
        return cls((ctypes.c_ubyte * 16)(*value.bytes_le))


class DisplayData(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("description", ctypes.c_wchar_p)]


class ByteBlob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


class _ValueUnion(ctypes.Union):
    _fields_ = [
        ("uint8", ctypes.c_uint8),
        ("uint16", ctypes.c_uint16),
        ("uint32", ctypes.c_uint32),
        ("pointer", ctypes.c_void_p),
    ]


class Value(ctypes.Structure):
    """FWP_VALUE0 and FWP_CONDITION_VALUE0 share this layout."""

    _fields_ = [("type", ctypes.c_int), ("value", _ValueUnion)]


class Range(ctypes.Structure):
    _fields_ = [("low", Value), ("high", Value)]


class Condition(ctypes.Structure):
    _fields_ = [("field", Guid), ("match", ctypes.c_int), ("value", Value)]


class _ActionUnion(ctypes.Union):
    _fields_ = [("filter_type", Guid), ("callout", Guid)]


class Action(ctypes.Structure):
    _anonymous_ = ("detail",)
    _fields_ = [("type", ctypes.c_uint32), ("detail", _ActionUnion)]


class _ContextUnion(ctypes.Union):
    _fields_ = [("raw", ctypes.c_uint64), ("provider", Guid)]


class Filter(ctypes.Structure):
    _fields_ = [
        ("key", Guid),
        ("display", DisplayData),
        ("flags", ctypes.c_uint32),
        ("provider", ctypes.POINTER(Guid)),
        ("provider_data", ByteBlob),
        ("layer", Guid),
        ("sublayer", Guid),
        ("weight", Value),
        ("condition_count", ctypes.c_uint32),
        ("conditions", ctypes.POINTER(Condition)),
        ("action", Action),
        ("context", _ContextUnion),
        ("reserved", ctypes.POINTER(Guid)),
        ("id", ctypes.c_uint64),
        ("effective_weight", Value),
    ]


class Sublayer(ctypes.Structure):
    _fields_ = [
        ("key", Guid),
        ("display", DisplayData),
        ("flags", ctypes.c_uint32),
        ("provider", ctypes.POINTER(Guid)),
        ("provider_data", ByteBlob),
        ("weight", ctypes.c_uint16),
    ]


class Session(ctypes.Structure):
    _fields_ = [
        ("key", Guid),
        ("display", DisplayData),
        ("flags", ctypes.c_uint32),
        ("wait", ctypes.c_uint32),
        ("process_id", ctypes.c_uint32),
        ("sid", ctypes.c_void_p),
        ("username", ctypes.c_wchar_p),
        ("kernel_mode", ctypes.c_int),
    ]


def filter_plan(
    sublayer: uuid.UUID = SUBLAYER,
) -> list[tuple[uuid.UUID, uuid.UUID, str]]:
    """(filter key, layer, kind) for every filter of one sublayer."""
    plan = []
    for layers, kinds in (
        (CONNECT_LAYERS, ("owners", "others", "local", "outside")),
        (ACCEPT_LAYERS, ("owners", "others", "outside")),
    ):
        plan.extend(
            (uuid.uuid5(sublayer, f"{layer}/{kind}"), layer, kind)
            for layer in layers
            for kind in kinds
        )
    return plan


def build_filter(
    key: uuid.UUID,
    layer: uuid.UUID,
    kind: str,
    users: dict[str, ByteBlob],
    *,
    sublayer: uuid.UUID = SUBLAYER,
    persistent: bool = True,
) -> tuple[Filter, list]:
    """One filter and the objects it points into, which must outlive its use.

    Conditions on the same field are alternatives; different fields must all match.
    """
    keep: list = []
    if kind in ("owners", "others"):
        action = _ACTION_PERMIT
        items = [
            Condition(
                Guid.of(_CONDITION_USER),
                _MATCH_EQUAL,
                Value(
                    _SECURITY_DESCRIPTOR,
                    _ValueUnion(pointer=ctypes.addressof(users[kind])),
                ),
            )
        ]
        keep.append(users[kind])
    else:
        action = _ACTION_BLOCK
        match = {"local": _MATCH_FLAGS_ALL_SET, "outside": _MATCH_FLAGS_NONE_SET}[kind]
        items = [
            Condition(
                Guid.of(_CONDITION_FLAGS),
                match,
                Value(_UINT32, _ValueUnion(uint32=_IS_LOOPBACK)),
            )
        ]
        if kind == "local":
            ranges = [
                Range(
                    Value(_UINT16, _ValueUnion(uint16=low)),
                    Value(_UINT16, _ValueUnion(uint16=high)),
                )
                for low, high in blocked_ports()
            ]
            keep.append(ranges)
            items.extend(
                Condition(
                    Guid.of(_CONDITION_REMOTE_PORT),
                    _MATCH_RANGE,
                    Value(_RANGE, _ValueUnion(pointer=ctypes.addressof(item))),
                )
                for item in ranges
            )
    conditions = (Condition * len(items))(*items)
    value = Filter()
    value.key, value.layer, value.sublayer = (
        Guid.of(key),
        Guid.of(layer),
        Guid.of(sublayer),
    )
    value.display = DisplayData(_TITLE, f"OpenAgent preview isolation: {kind}")
    value.flags = _PERSISTENT if persistent else 0
    value.weight = Value(_UINT8, _ValueUnion(uint8=_WEIGHTS[kind]))
    value.condition_count, value.conditions = len(conditions), conditions
    value.action.type = action
    return value, [conditions, *keep]


def _engine(*, dynamic: bool = False):
    if os.name != "nt":
        raise RuntimeError(
            "the preview account's connection filters are a Windows facility"
        )
    library = ctypes.WinDLL("fwpuclnt")
    handle, pointer, dword = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32
    for name, arguments in {
        "FwpmEngineOpen0": (
            ctypes.c_wchar_p,
            dword,
            pointer,
            pointer,
            ctypes.POINTER(handle),
        ),
        "FwpmEngineClose0": (handle,),
        "FwpmTransactionBegin0": (handle, dword),
        "FwpmTransactionCommit0": (handle,),
        "FwpmTransactionAbort0": (handle,),
        "FwpmSubLayerAdd0": (handle, ctypes.POINTER(Sublayer), pointer),
        "FwpmSubLayerDeleteByKey0": (handle, ctypes.POINTER(Guid)),
        "FwpmFilterAdd0": (
            handle,
            ctypes.POINTER(Filter),
            pointer,
            ctypes.POINTER(ctypes.c_uint64),
        ),
        "FwpmFilterDeleteByKey0": (handle, ctypes.POINTER(Guid)),
    }.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, ctypes.c_uint32
    # Everything added through a dynamic session is removed by Windows when it closes.
    session = Session(flags=_DYNAMIC_SESSION) if dynamic else None
    engine = handle()
    _check(
        library.FwpmEngineOpen0(
            None,
            _AUTHENTICATION_WINNT,
            None,
            ctypes.byref(session) if session else None,
            ctypes.byref(engine),
        ),
        "open",
    )
    return library, engine


def _check(status: int, action: str, *, allowed: set[int] = frozenset()) -> None:
    if status and status not in allowed:
        raise RuntimeError(
            f"Windows refused to {action} the local-service filter (error 0x{status:08X})"
        )


def _user_blob(text: str) -> tuple[ByteBlob, ctypes.c_void_p]:
    """The binary form of a security descriptor; the second value must be freed."""
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
    )
    descriptor, size = ctypes.c_void_p(), ctypes.c_uint32()
    if not convert(text, 1, ctypes.byref(descriptor), ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    return ByteBlob(size.value, descriptor.value), descriptor


def _delete(library, engine) -> None:
    for key in (*(item[0] for item in filter_plan()), *_RETIRED_FILTERS):
        _check(
            library.FwpmFilterDeleteByKey0(engine, ctypes.byref(Guid.of(key))),
            "remove",
            allowed=_NOT_FOUND,
        )
    _check(
        library.FwpmSubLayerDeleteByKey0(engine, ctypes.byref(Guid.of(SUBLAYER))),
        "remove",
        allowed=_NOT_FOUND,
    )


def _run(library, engine, change) -> None:
    """All of ``change`` or none of it: a block is never saved without the permits before it."""
    _check(library.FwpmTransactionBegin0(engine, 0), "change")
    try:
        change(library, engine)
        _check(library.FwpmTransactionCommit0(engine), "save")
    except BaseException:
        library.FwpmTransactionAbort0(engine)
        raise


def _transaction(change) -> None:
    library, engine = _engine()
    try:
        _run(library, engine, change)
    finally:
        library.FwpmEngineClose0(engine)


def _add(
    library, engine, sid: str, owner: str, sublayer: uuid.UUID, persistent: bool
) -> None:
    if not _ACCOUNT_SID.match(sid) or not _ACCOUNT_SID.match(owner):
        raise ValueError("unexpected account identifier")
    if sid == owner:
        raise ValueError("the preview account cannot be the owner's account")
    blobs: dict[str, tuple[ByteBlob, ctypes.c_void_p]] = {}
    try:
        blobs["owners"] = _user_blob(owner_descriptor(owner))
        blobs["others"] = _user_blob(others_descriptor(sid))
        users = {kind: blob for kind, (blob, _) in blobs.items()}
        group = Sublayer(
            Guid.of(sublayer),
            DisplayData(_TITLE, _TITLE),
            _PERSISTENT if persistent else 0,
            None,
            ByteBlob(),
            _SUBLAYER_WEIGHT,
        )
        _check(library.FwpmSubLayerAdd0(engine, ctypes.byref(group), None), "add")
        for key, layer, kind in filter_plan(sublayer):
            value, keep = build_filter(
                key, layer, kind, users, sublayer=sublayer, persistent=persistent
            )
            _check(
                library.FwpmFilterAdd0(engine, ctypes.byref(value), None, None), "add"
            )
            del keep
    finally:
        for _, descriptor in blobs.values():
            ctypes.WinDLL("kernel32").LocalFree(descriptor)


def apply(sid: str, owner: str) -> None:
    """Install or replace the filters for ``sid``. Needs administrator rights."""

    def change(library, engine) -> None:
        _delete(library, engine)
        _add(library, engine, sid, owner, SUBLAYER, True)

    _transaction(change)


@contextmanager
def trial(sid: str, owner: str):
    """The same filters temporarily: they vanish when this block, or this process, ends."""
    library, engine = _engine(dynamic=True)
    try:
        _run(
            library, engine, lambda a, b: _add(a, b, sid, owner, TRIAL_SUBLAYER, False)
        )
        yield
    finally:
        library.FwpmEngineClose0(engine)


def remove() -> None:
    """Remove the filters. Needs administrator rights."""
    _transaction(_delete)
