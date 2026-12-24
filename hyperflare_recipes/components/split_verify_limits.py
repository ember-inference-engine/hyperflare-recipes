# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free prefix-limit geometry for split speculative verification rounds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SplitVerifyLimitGeometry:
    """Published host prefix-limit domain for one split verification graph.

    The host may submit prefix limits up to the catalog's published verification
    width even when a target graph has no SA-extension inputs. ``clamp_limits``
    marks that limits above ``proposal_width`` must still be validated against
    ``published_width`` and clamped to ``proposal_width`` before causal prefix
    allocation, whose confidence depth is ``proposal_width - 1``.
    """

    proposal_width: int
    target_width: int
    published_width: int
    clamp_limits: bool

    def __post_init__(self) -> None:
        for name in ("proposal_width", "target_width", "published_width"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"split verify limit geometry {name} must be an integer >= 2")
        if self.proposal_width > self.published_width:
            raise ValueError("split verify proposal width must not exceed published verification width")
        if self.target_width > self.published_width:
            raise ValueError("split verify target width must not exceed published verification width")
        if self.clamp_limits != (self.published_width > self.proposal_width):
            raise ValueError("split verify limit clamping must match published width exceeding proposal width")

    def accepts_host_limit(self, raw_limit: int) -> bool:
        """Return whether ``raw_limit`` lies in the published positive limit domain."""
        if type(raw_limit) is not int:
            raise TypeError("split verify host prefix limit must be an integer")
        return 1 <= raw_limit <= self.published_width

    def allocation_limit(self, raw_limit: int) -> int:
        """Clamp a published host limit to the causal prefix allocator's depth domain."""
        if not self.accepts_host_limit(raw_limit):
            raise ValueError("split verify host prefix limit is outside the published domain")
        if self.clamp_limits and raw_limit > self.proposal_width:
            return self.proposal_width
        return raw_limit


def split_verify_limit_geometry(
    *,
    proposal_width: int,
    target_width: int,
    reported_verification_width: int | None = None,
    sa_extension_depth: int = 0,
) -> SplitVerifyLimitGeometry:
    """Resolve the published limit domain for one split verification graph.

    ``reported_verification_width`` is the catalog-level width advertised to the
    host; when it is wider than the graph target (for example a no-SA-tail graph
    or a packed-capacity-trimmed SA graph in an SA-enabled catalog), host limits
    up to that published width remain valid and are clamped to ``proposal_width``
    for the probabilistic prefix phase. SA-extension wiring requires the graph
    target width to equal ``proposal_width + sa_extension_depth``. Without SA
    extension and without a wider published width, host limits keep the graph
    target domain up to the proposal width unchanged.
    """
    if type(sa_extension_depth) is not int or sa_extension_depth < 0:
        raise ValueError("split verify SA extension depth must be a nonnegative integer")
    if reported_verification_width is not None and (
        type(reported_verification_width) is not int or reported_verification_width < target_width
    ):
        raise ValueError("reported verification width must be an integer >= target width")
    reported = target_width if reported_verification_width is None else reported_verification_width
    if sa_extension_depth > 0 and target_width != proposal_width + sa_extension_depth:
        raise ValueError("SA-extended split verify target width must equal proposal width plus SA extension depth")
    published_width = max(proposal_width, reported)
    return SplitVerifyLimitGeometry(
        proposal_width=proposal_width,
        target_width=target_width,
        published_width=published_width,
        clamp_limits=published_width > proposal_width,
    )
