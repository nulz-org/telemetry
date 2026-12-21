"""Layer 1 runtime CAN frame decoder driven by a ``TelemetryDef`` v1."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping

from nulz_telemetry.channels import ChannelDef, ChannelLookup
from nulz_telemetry.derived import DerivedEngine
from nulz_telemetry.loader import resolve_variant
from nulz_telemetry.model import _SKIP_SIGNAL, FrameDef, TelemetryDef, TelemetryDefError

_MAX_EXTENDED_CAN_ID = 0x1FFFFFFF


@runtime_checkable
class _FrameSender(Protocol):
    def send_frame(self, can_id: int, data: bytes) -> object: ...


def _decode_matching_frames(
    frames: tuple[FrameDef, ...],
    payload: bytes,
) -> dict[str, Any]:
    nbytes = len(payload)
    decoded: dict[str, Any] = {}
    for frame in frames:
        if frame.dlc_exact is not None and nbytes != frame.dlc_exact:
            continue
        if nbytes < frame.dlc_min:
            continue
        mux_val = (
            frame.mux_selector.placement.extract(payload)
            if frame.mux_selector is not None
            else None
        )
        for sig in frame.signals:
            if sig.mux_value is not None and mux_val != sig.mux_value:
                continue
            val = sig.decode(payload)
            if val is _SKIP_SIGNAL:
                continue
            decoded[sig.key] = val
    return decoded


class TelemetryFrameDecoder:
    """Universal CAN frame decoder driven strictly by a ``TelemetryDef`` v1."""

    def __init__(
        self,
        telemetry_def: TelemetryDef,
        *,
        base_can_id: int | None = None,
        variant_context: Mapping[str, Any] | None = None,
        priority: int = 50,
    ) -> None:
        resolved = resolve_variant(telemetry_def, variant_context)
        self.telemetry_def = resolved
        self.decoder_id: str = resolved.def_id
        self.display_name: str = resolved.display_name or resolved.def_id
        self.priority: int = int(priority)
        self.base_can_id: int = int(resolved.base_can_id if base_can_id is None else base_can_id)
        if self.base_can_id < 0 or self.base_can_id > _MAX_EXTENDED_CAN_ID:
            raise TelemetryDefError(
                f"base_can_id 0x{self.base_can_id:X} out of range 0..0x1FFFFFFF"
            )

        by_id: dict[tuple[int, bool], list[FrameDef]] = {}
        for f in resolved.frames:
            cid = f.resolved_can_id(self.base_can_id)
            by_id.setdefault((cid, f.is_extended_id), []).append(f)
        self._frames_by_id: dict[tuple[int, bool], tuple[FrameDef, ...]] = {
            k: tuple(v) for k, v in by_id.items()
        }
        self._supported_std_ids: frozenset[int] = frozenset(
            cid for (cid, ext) in self._frames_by_id if not ext
        )

        base_defs = tuple(
            [sig.channel for f in resolved.frames for sig in f.signals]
            + [poll.channel for poll in resolved.poll_signals]
        )
        self._derived_engine = DerivedEngine(
            ChannelLookup(base_defs),
            [(d.channel, d.formula) for d in resolved.derived],
        )

        self._latest_values: dict[str, Any] = {}
        self._expected_identity: tuple[int, int] | None = None
        if resolved.wire_identity is not None and resolved.wire_identity.expected_crc16 is not None:
            self._expected_identity = (
                resolved.wire_identity.protocol_version,
                resolved.wire_identity.expected_crc16,
            )
        self._reported_version: int | None = None
        self._reported_crc16: int | None = None
        self._schema_verified: bool = False

    @property
    def expected_identity(self) -> tuple[int, int] | None:
        return self._expected_identity

    @property
    def reported_identity(self) -> tuple[int, int] | None:
        if self._reported_version is None or self._reported_crc16 is None:
            return None
        return (self._reported_version, self._reported_crc16)

    @property
    def schema_verified(self) -> bool:
        return self._schema_verified

    @property
    def derived_errors(self) -> Mapping[str, str]:
        return self._derived_engine.errors

    def channel_defs(self) -> tuple[ChannelDef, ...]:
        return self.telemetry_def.all_channel_defs()

    def supported_can_ids(self) -> frozenset[int]:
        return self._supported_std_ids

    def can_handle_frame(self, can_id: int, *, is_extended_id: bool = False) -> bool:
        return (can_id, bool(is_extended_id)) in self._frames_by_id

    def reset(self) -> None:
        self._latest_values.clear()
        self._derived_engine.reset()
        self._reported_version = None
        self._reported_crc16 = None
        self._schema_verified = False

    def _update_wire_identity(self, decoded: Mapping[str, Any]) -> None:
        wi = self.telemetry_def.wire_identity
        if wi is None:
            return
        if wi.version_key in decoded and isinstance(decoded[wi.version_key], (int, float)):
            self._reported_version = int(decoded[wi.version_key])
        if wi.crc_key in decoded and isinstance(decoded[wi.crc_key], (int, float)):
            self._reported_crc16 = int(decoded[wi.crc_key])
        if (
            self._expected_identity is not None
            and self._reported_version is not None
            and self._reported_crc16 is not None
        ):
            self._schema_verified = (
                self._reported_version,
                self._reported_crc16,
            ) == self._expected_identity

    def _evaluate_derived(self, decoded: dict[str, Any], timestamp: float | None) -> None:
        ts_raw = float(timestamp) if timestamp is not None else None
        ts = ts_raw if (ts_raw is not None and math.isfinite(ts_raw)) else None
        derived_vals = self._derived_engine.evaluate_all(
            self._latest_values,
            timestamp=ts,
            changed_keys=decoded.keys(),
        )
        for k, v in derived_vals.items():
            if v is None:
                if k in self._latest_values:
                    self._latest_values.pop(k, None)
                    decoded[k] = None
            else:
                decoded[k] = v
                self._latest_values[k] = v

    def decode_frame(
        self,
        can_id: int,
        data: bytes,
        *,
        is_extended_id: bool = False,
        timestamp: float | None = 0.0,
    ) -> Mapping[str, Any] | None:
        frames = self._frames_by_id.get((can_id, bool(is_extended_id)))
        if frames is None or not frames:
            return None
        decoded = _decode_matching_frames(frames, bytes(data))
        if not decoded:
            return None

        self._update_wire_identity(decoded)
        for k, v in decoded.items():
            if v is None:
                self._latest_values.pop(k, None)
            else:
                self._latest_values[k] = v

        if self.telemetry_def.derived:
            self._evaluate_derived(decoded, timestamp)

        return decoded

    def start_stream(self, connection: object, **options: object) -> bool:
        del options
        ctrl = self.telemetry_def.control
        if ctrl is None or "start" not in ctrl.commands or not isinstance(connection, _FrameSender):
            return False
        connection.send_frame(self.base_can_id + ctrl.can_id_offset, ctrl.commands["start"])
        return True

    def stop_stream(self, connection: object) -> None:
        ctrl = self.telemetry_def.control
        if ctrl is not None and "stop" in ctrl.commands and isinstance(connection, _FrameSender):
            connection.send_frame(self.base_can_id + ctrl.can_id_offset, ctrl.commands["stop"])

    def handle_control(self, command: str, payload: object = None) -> bytes | None:
        del payload
        ctrl = self.telemetry_def.control
        if ctrl is None:
            return None
        return ctrl.commands.get(str(command or "").strip().lower())


__all__ = ["TelemetryFrameDecoder"]
