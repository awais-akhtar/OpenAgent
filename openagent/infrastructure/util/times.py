"""Timestamp and time zone parsing shared by the calendar, scheduler and retrieval code."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

# Windows zone names, as Outlook and Exchange write them in TZID (CLDR windowsZones).
_WINDOWS_ZONES = dict(
    line.split("=")
    for line in """\
Dateline Standard Time=Etc/GMT+12
Hawaiian Standard Time=Pacific/Honolulu
Alaskan Standard Time=America/Anchorage
Pacific Standard Time=America/Los_Angeles
US Mountain Standard Time=America/Phoenix
Mountain Standard Time=America/Denver
Central America Standard Time=America/Guatemala
Central Standard Time=America/Chicago
Central Standard Time (Mexico)=America/Mexico_City
Canada Central Standard Time=America/Regina
SA Pacific Standard Time=America/Bogota
Eastern Standard Time=America/New_York
US Eastern Standard Time=America/Indiana/Indianapolis
Atlantic Standard Time=America/Halifax
SA Western Standard Time=America/La_Paz
Pacific SA Standard Time=America/Santiago
Newfoundland Standard Time=America/St_Johns
E. South America Standard Time=America/Sao_Paulo
Argentina Standard Time=America/Buenos_Aires
SA Eastern Standard Time=America/Cayenne
Azores Standard Time=Atlantic/Azores
Cape Verde Standard Time=Atlantic/Cape_Verde
UTC=Etc/UTC
GMT Standard Time=Europe/London
Greenwich Standard Time=Atlantic/Reykjavik
Morocco Standard Time=Africa/Casablanca
W. Europe Standard Time=Europe/Berlin
Central Europe Standard Time=Europe/Budapest
Romance Standard Time=Europe/Paris
Central European Standard Time=Europe/Warsaw
W. Central Africa Standard Time=Africa/Lagos
GTB Standard Time=Europe/Bucharest
FLE Standard Time=Europe/Kiev
E. Europe Standard Time=Europe/Chisinau
Egypt Standard Time=Africa/Cairo
South Africa Standard Time=Africa/Johannesburg
Israel Standard Time=Asia/Jerusalem
Jordan Standard Time=Asia/Amman
Turkey Standard Time=Europe/Istanbul
Arabic Standard Time=Asia/Baghdad
Arab Standard Time=Asia/Riyadh
Russian Standard Time=Europe/Moscow
E. Africa Standard Time=Africa/Nairobi
Iran Standard Time=Asia/Tehran
Arabian Standard Time=Asia/Dubai
Azerbaijan Standard Time=Asia/Baku
Afghanistan Standard Time=Asia/Kabul
West Asia Standard Time=Asia/Tashkent
Ekaterinburg Standard Time=Asia/Yekaterinburg
Pakistan Standard Time=Asia/Karachi
India Standard Time=Asia/Kolkata
Sri Lanka Standard Time=Asia/Colombo
Nepal Standard Time=Asia/Kathmandu
Central Asia Standard Time=Asia/Almaty
Bangladesh Standard Time=Asia/Dhaka
Myanmar Standard Time=Asia/Yangon
SE Asia Standard Time=Asia/Bangkok
China Standard Time=Asia/Shanghai
Singapore Standard Time=Asia/Singapore
W. Australia Standard Time=Australia/Perth
Taipei Standard Time=Asia/Taipei
Tokyo Standard Time=Asia/Tokyo
Korea Standard Time=Asia/Seoul
Cen. Australia Standard Time=Australia/Adelaide
AUS Central Standard Time=Australia/Darwin
E. Australia Standard Time=Australia/Brisbane
AUS Eastern Standard Time=Australia/Sydney
Tasmania Standard Time=Australia/Hobart
West Pacific Standard Time=Pacific/Port_Moresby
New Zealand Standard Time=Pacific/Auckland
Fiji Standard Time=Pacific/Fiji
Tonga Standard Time=Pacific/Tongatapu""".splitlines()
)


class _ComputerZone(tzinfo):
    """This computer's zone, with the operating system's clock-change rules."""

    def utcoffset(self, value: datetime | None) -> timedelta:
        try:
            return (
                (value or datetime.now()).replace(tzinfo=None).astimezone().utcoffset()
            )
        except (OSError, OverflowError, ValueError):  # Windows has no rules before 1970
            return timedelta(seconds=-time.timezone)

    def dst(self, value: datetime | None) -> None:
        return None

    def fromutc(self, value: datetime) -> datetime:
        try:
            return value.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=self)
        except (OSError, OverflowError, ValueError):
            return value - timedelta(seconds=time.timezone)


_COMPUTER_ZONE = _ComputerZone()


def local_zone() -> tzinfo:
    """The zone a time without one is read in."""
    return _COMPUTER_ZONE


def as_local(value: datetime) -> datetime:
    """A naive time read as local time; an aware one unchanged."""
    return value if value.tzinfo else value.replace(tzinfo=local_zone())


def resolve_zone(tzid: str) -> tzinfo | None:
    """The zone for an IANA name, a Windows name, a path-prefixed IANA name or "local", else None."""
    name = tzid.strip().strip('"')
    if name == "local":
        return local_zone()
    parts = name.split("/")
    # Some exporters prefix the IANA name, e.g. "/mozilla.org/20050126_1/Europe/London".
    candidates = [_WINDOWS_ZONES.get(name, name)]
    if name.startswith("/"):
        candidates += ["/".join(parts[-3:]), "/".join(parts[-2:])]
    for candidate in candidates:
        try:
            return ZoneInfo(candidate)
        except (KeyError, ValueError, OSError):
            continue
    return None


def parse_iso_z(value: str) -> datetime:
    """``datetime.fromisoformat`` that also accepts a trailing ``Z`` as UTC.

    Naive input stays naive and offsets are kept, exactly as ``fromisoformat``
    returns them; invalid text raises ``ValueError``.
    """
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
