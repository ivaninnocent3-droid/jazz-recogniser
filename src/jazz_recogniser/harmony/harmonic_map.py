
from __future__ import annotations
from dataclasses import dataclass
import math

from jazz_recogniser.harmony.chord import Chord
from jazz_recogniser.harmony.roman_numerals import ChordInterpretation
from jazz_recogniser.harmony.harmonic_context import (
    analyse_resolution_aftermath as calculate_resolution_aftermath,
    detect_dominant_resolutions,
)
from jazz_recogniser.harmony.key_analysis import (
    CandidateKey,
    MAJOR_SCALE_INTERVALS,
    MINOR_SCALE_INTERVALS,
    generate_candidate_keys,
    score_progression_against_keys,
)
from jazz_recogniser.harmony.roman_numerals import (
    build_scale_pitch_classes,
    chord_scale_compatibility,
)


@dataclass(frozen=True)
class KeyHypothesis:
    """Represent a possible key and the evidence supporting it."""

    key: CandidateKey
    score: float
    confidence: float | None = None

@dataclass(frozen=True)
class DominantResolution:
    """Represent a dominant chord resolving to the following chord."""

    from_event_index: int
    to_event_index: int
    root_motion_semitones: int
    resolution_type: str


@dataclass(frozen=True)
class KeyCompatibility:
    """Represent how well an individual chord fits a candidate key."""

    key: CandidateKey
    compatibility: float


@dataclass(frozen=True)
class HarmonicEvent:
    """Represent an individual chord event in a progression."""

    event_index: int
    section_id: str
    bar_number: int
    beat: float
    duration: float
    symbol: str
    chord: Chord
    interpretations: tuple[ChordInterpretation, ...] = ()
    key_compatibilities: tuple[KeyCompatibility, ...] = ()


@dataclass(frozen=True)
class Tonicisation:
    """Represent a temporary emphasis on another tonal centre."""

    target_key: CandidateKey
    dominant_event_index: int
    resolution_event_index: int
    evidence: tuple[str, ...] = ()
    confidence: float | None = None
    following_harmony_compatibility: float | None = None
    supporting_event_indices: tuple[int, ...] = ()
    surrounding_key: CandidateKey | None = None
    preceding_harmony_compatibility: float | None = None
    contrast: float | None = None
    following_surrounding_key_compatibility: float | None = None


@dataclass(frozen=True)
class TonalRegion:
    """Represent a persistent tonal context across part of a progression.

    The start index is inclusive and the end index is exclusive.
    """

    start_event_index: int
    end_event_index: int
    candidates: tuple[KeyHypothesis, ...]

@dataclass(frozen=True)
class RegionKeyComparison:
    """Compare two candidate keys across consecutive tonal regions."""

    previous_key: CandidateKey
    next_key: CandidateKey
    previous_key_before: float
    previous_key_after: float
    next_key_before: float
    next_key_after: float

@dataclass(frozen=True)
class ModulationEvidence:
    """Record how key compatibility changes between tonal regions."""

    previous_key: CandidateKey
    next_key: CandidateKey

    previous_key_fit_change: float
    next_key_fit_change: float

    relative_advantage_before: float
    relative_advantage_after: float
    relative_advantage_change: float

@dataclass(frozen=True)
class ModulationContextEvidence:
    """Record additional harmonic evidence for a possible modulation."""

    compatibility: ModulationEvidence

    dominant_resolution_indices: tuple[int, ...] = ()
    tonicisation_indices: tuple[int, ...] = ()

    early_previous_key_fit: float | None = None
    early_next_key_fit: float | None = None

    late_previous_key_fit: float | None = None
    late_next_key_fit: float | None = None


@dataclass(frozen=True)
class Modulation:
    """Represent a transition between two tonal regions."""

    from_region_index: int
    to_region_index: int
    evidence: tuple[str, ...] = ()
    confidence: float | None = None

@dataclass(frozen=True)
class ModulationAssessment:
    """Represent the evidence and outcome for a possible modulation."""

    from_region_index: int
    to_region_index: int
    previous_key: CandidateKey
    next_key: CandidateKey
    status: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class HarmonicMap:
    """Represent the complete harmonic analysis of a progression."""

    chart_id: str
    events: tuple[HarmonicEvent, ...]
    tonicisations: tuple[Tonicisation, ...] = ()
    tonal_regions: tuple[TonalRegion, ...] = ()
    modulations: tuple[Modulation, ...] = ()
    dominant_resolutions: tuple[DominantResolution, ...] = ()
    resolution_aftermath: tuple[ResolutionAftermath, ...] = ()
    modulation_assessments: tuple[ModulationAssessment, ...] = ()

@dataclass(frozen=True)
class ResolutionAftermath:
    """Represent the harmonic context following a dominant resolution."""

    resolution: DominantResolution
    target_duration: float
    target_event_count: int
    following_symbol: str | None
    dominant_duration: float
    target_to_dominant_duration_ratio: float | None
    outcome: str

def progression_to_harmonic_events(
    progression: dict,
) -> tuple[HarmonicEvent, ...]:
    """Convert an extracted chord progression into harmonic events."""
    events = []

    for event_index, chord_data in enumerate(progression["progression"]):
        chord = Chord(
            root=chord_data["root"],
            root_pitch_class=chord_data["root_pitch_class"],
            quality=chord_data["quality"],
            alterations=chord_data["alterations"],
        )

        event = HarmonicEvent(
            event_index=event_index,
            section_id=chord_data["section_id"],
            bar_number=chord_data["bar_number"],
            beat=chord_data["beat"],
            duration=chord_data["duration"],
            symbol=chord_data["symbol"],
            chord=chord,
        )

        events.append(event)

    return tuple(events)

def analyse_harmonic_events(
    progression: dict,
    events: tuple[HarmonicEvent, ...],
    candidate_keys: tuple[CandidateKey, ...],
) -> tuple[HarmonicEvent, ...]:
    """Attach key interpretations and compatibility to each harmonic event."""

    key_results = score_progression_against_keys(
        progression,
        candidate_keys,
    )

    analysed_events = []

    for event_index, event in enumerate(events):
        interpretations = []
        compatibilities = []

        for result in key_results:
            chord_result = result["chords"][event_index]

            interpretations.extend(
                ChordInterpretation(
                    tonic=result["tonic"],
                    roman_numeral=interpretation["roman_numeral"],
                    scale_name=interpretation["scale_name"],
                    interpretation_type=interpretation["interpretation_type"],
                )
                for interpretation in chord_result["interpretations"]
            )

            compatibilities.append(
                KeyCompatibility(
                    key=CandidateKey(
                        tonic=result["tonic"],
                        mode=result["mode"],
                    ),
                    compatibility=chord_result["compatibility"],
                )
            )

        analysed_events.append(
            HarmonicEvent(
                event_index=event.event_index,
                section_id=event.section_id,
                bar_number=event.bar_number,
                beat=event.beat,
                duration=event.duration,
                symbol=event.symbol,
                chord=event.chord,
                interpretations=tuple(interpretations),
                key_compatibilities=tuple(compatibilities),
            )
        )

    return tuple(analysed_events)

def analyse_dominant_resolutions(
    progression: dict,
) -> tuple[DominantResolution, ...]:
    """Detect dominant resolutions and convert them into harmonic-map objects."""

    resolutions = detect_dominant_resolutions(progression)

    return tuple(
        DominantResolution(
            from_event_index=resolution["from_event_index"],
            to_event_index=resolution["to_event_index"],
            root_motion_semitones=resolution["root_motion_semitones"],
            resolution_type=resolution["resolution_type"],
        )
        for resolution in resolutions
    )

def analyse_dominant_aftermath(
    progression: dict,
) -> tuple[ResolutionAftermath, ...]:
    """Analyse the context following detected dominant resolutions."""

    raw_resolutions = detect_dominant_resolutions(progression)

    if not raw_resolutions:
        return ()

    aftermath_results = calculate_resolution_aftermath(
        progression,
        raw_resolutions,
    )

    results = []

    for aftermath in aftermath_results:
        raw_resolution = aftermath["resolution"]

        resolution = DominantResolution(
            from_event_index=raw_resolution["from_event_index"],
            to_event_index=raw_resolution["to_event_index"],
            root_motion_semitones=raw_resolution["root_motion_semitones"],
            resolution_type=raw_resolution["resolution_type"],
        )

        following_chord = aftermath["following_chord"]

        results.append(
            ResolutionAftermath(
                resolution=resolution,
                target_duration=aftermath["target_duration"],
                target_event_count=aftermath["target_event_count"],
                following_symbol=(
                    following_chord["symbol"]
                    if following_chord is not None
                    else None
                ),
                dominant_duration=aftermath["dominant_duration"],
                target_to_dominant_duration_ratio=aftermath[
                    "target_to_dominant_duration_ratio"
                ],
                outcome=aftermath["outcome"],
            )
        )

    return tuple(results)

def detect_tonicisations(
    events: tuple[HarmonicEvent, ...],
    aftermaths: tuple[ResolutionAftermath, ...],
    surrounding_key: CandidateKey | None = None,
) -> tuple[Tonicisation, ...]:
    """Identify candidate tonicisations from dominant resolutions."""

    tonicisations = []

    for aftermath in aftermaths:
        resolution = aftermath.resolution

        if resolution.resolution_type == "major_tonic":
            mode = "major"
        elif resolution.resolution_type == "minor_tonic":
            mode = "minor"
        else:
            continue

        target_event = events[resolution.to_event_index]

        last_target_index = resolution.to_event_index

        while (
            last_target_index + 1 < len(events)
            and events[last_target_index + 1].symbol == target_event.symbol
        ):
            last_target_index += 1

        following_compatibility, supporting_indices = (
            score_following_harmony(
                events,
                CandidateKey(
                    tonic=target_event.chord.root,
                    mode=mode,
                ),
                last_target_index + 1,
            )
        )

        preceding_compatibility = None
        following_surrounding_compatibility = None
        contrast = None

        if surrounding_key is not None:
            preceding_compatibility, _ = score_preceding_harmony(
                events,
                surrounding_key,
                resolution.from_event_index,
            )

            supporting_events = tuple(
                events[index] for index in supporting_indices
            )

            following_surrounding_compatibility = (
                score_harmony_events(
                    supporting_events,
                    surrounding_key,
                )
            )

            if (
                following_compatibility is not None
                and following_surrounding_compatibility is not None
            ):
                contrast = (
                    following_compatibility
                    - following_surrounding_compatibility
                )

        evidence = [
            f"dominant_resolves_to_{mode}_tonic",
        ]

        if aftermath.target_event_count > 1:
            evidence.append("target_chord_repeats")

        evidence.append(
            f"target_duration_{aftermath.target_duration}_beats"
        )

        if aftermath.following_symbol is not None:
            evidence.append(
                f"followed_by_{aftermath.following_symbol}"
            )

        tonicisations.append(
            Tonicisation(
                target_key=CandidateKey(
                    tonic=target_event.chord.root,
                    mode=mode,
                ),
                dominant_event_index=resolution.from_event_index,
                resolution_event_index=resolution.to_event_index,
                following_harmony_compatibility=following_compatibility,
                supporting_event_indices=supporting_indices,
                evidence=tuple(evidence),
                surrounding_key=surrounding_key,
                preceding_harmony_compatibility=preceding_compatibility,
                contrast=contrast,
                following_surrounding_key_compatibility=(
                    following_surrounding_compatibility
                ),
            )
        )

    return tuple(tonicisations)

def score_following_harmony(
    events: tuple[HarmonicEvent, ...],
    target_key: CandidateKey,
    start_index: int,
    max_events: int = 2,
) -> tuple[float | None, tuple[int, ...]]:
    """Score subsequent chords against a candidate tonicisation key."""

    following_events = []

    for event in events[start_index:]:
        if following_events and (
            event.section_id != following_events[0].section_id
        ):
            break

        following_events.append(event)

        if len(following_events) >= max_events:
            break

    if not following_events:
        return None, ()

    if target_key.mode == "major":
        scale_intervals = (MAJOR_SCALE_INTERVALS,)
    else:
        scale_intervals = tuple(MINOR_SCALE_INTERVALS.values())

    scale_pitch_classes = tuple(
        build_scale_pitch_classes(target_key.tonic, intervals)
        for intervals in scale_intervals
    )

    weighted_score = 0.0
    total_duration = 0.0

    for event in following_events:
        compatibility = max(
            chord_scale_compatibility(event.chord, scale)
            for scale in scale_pitch_classes
        )

        weighted_score += compatibility * event.duration
        total_duration += event.duration

    score = score_harmony_events(
        tuple(following_events),
        target_key,
    )

    return score, tuple(
        event.event_index for event in following_events
    )

def score_harmony_events(
    events: tuple[HarmonicEvent, ...],
    candidate_key: CandidateKey,
) -> float | None:
    """Calculate duration-weighted compatibility with a candidate key."""

    if not events:
        return None

    if candidate_key.mode == "major":
        scales = (MAJOR_SCALE_INTERVALS,)
    else:
        scales = tuple(MINOR_SCALE_INTERVALS.values())

    scale_pitch_classes = tuple(
        build_scale_pitch_classes(candidate_key.tonic, intervals)
        for intervals in scales
    )

    weighted_score = 0.0
    total_duration = 0.0

    for event in events:
        compatibility = max(
            chord_scale_compatibility(event.chord, scale)
            for scale in scale_pitch_classes
        )

        weighted_score += compatibility * event.duration
        total_duration += event.duration

    return (
        weighted_score / total_duration
        if total_duration > 0
        else None
    )


def score_tonal_region(
    events: tuple[HarmonicEvent, ...],
    candidate_keys: tuple[CandidateKey, ...],
) -> tuple[KeyHypothesis, ...]:
    """Rank candidate keys by their compatibility with a tonal region."""

    hypotheses = []

    for candidate_key in candidate_keys:
        score = score_harmony_events(events, candidate_key)

        if score is not None:
            hypotheses.append(
                KeyHypothesis(
                    key=candidate_key,
                    score=score,
                )
            )

    return tuple(
        sorted(
            hypotheses,
            key=lambda hypothesis: hypothesis.score,
            reverse=True,
        )
    )


def segment_tonal_regions(
    events: tuple[HarmonicEvent, ...],
    candidate_keys: tuple[CandidateKey, ...],
    boundary_penalty: float = 2.0,
    minimum_region_duration: float = 8.0,
    candidate_score_tolerance: float = 0.05,
) -> tuple[TonalRegion, ...]:
    """Find the best contiguous segmentation into persistent tonal regions."""

    if boundary_penalty < 0:
        raise ValueError("boundary_penalty cannot be negative")

    if minimum_region_duration <= 0:
        raise ValueError("minimum_region_duration must be positive")

    if candidate_score_tolerance < 0:
        raise ValueError("candidate_score_tolerance cannot be negative")

    if not events or not candidate_keys:
        return ()

    if any(
        not math.isfinite(event.duration) or event.duration <= 0
        for event in events
    ):
        raise ValueError("Event durations must be finite and positive")

    event_count = len(events)

    # Build cumulative duration and compatibility scores for each key.
    duration_prefix = [0.0]
    score_prefixes = [
        [0.0] for _ in candidate_keys
    ]

    for event in events:
        duration_prefix.append(
            duration_prefix[-1] + event.duration
        )

        for key_index, candidate_key in enumerate(candidate_keys):
            compatibility = score_harmony_events(
                (event,),
                candidate_key,
            )

            score_prefixes[key_index].append(
                score_prefixes[key_index][-1]
                + compatibility * event.duration
            )

    # Each entry stores the best objective score and its regions
    # for the corresponding prefix of the progression.
    best_paths: list[
        tuple[float, tuple[TonalRegion, ...]] | None
    ] = [None] * (event_count + 1)

    best_paths[0] = (0.0, ())

    for end in range(1, event_count + 1):
        for start in range(end):
            duration = (
                duration_prefix[end] - duration_prefix[start]
            )

            is_whole_progression = (
                start == 0 and end == event_count
            )

            if (
                duration < minimum_region_duration
                and not is_whole_progression
            ):
                continue

            previous_path = best_paths[start]

            if previous_path is None:
                continue

            hypotheses = []

            for key_index, candidate_key in enumerate(candidate_keys):
                score = (
                    score_prefixes[key_index][end]
                    - score_prefixes[key_index][start]
                ) / duration

                hypotheses.append(
                    KeyHypothesis(
                        key=candidate_key,
                        score=score,
                    )
                )

            hypotheses.sort(
                key=lambda hypothesis: hypothesis.score,
                reverse=True,
            )

            if not hypotheses:
                continue

            best_score = hypotheses[0].score

            plausible_hypotheses = tuple(
                hypothesis
                for hypothesis in hypotheses
                if best_score - hypothesis.score
                <= candidate_score_tolerance
            )

            region = TonalRegion(
                start_event_index=start,
                end_event_index=end,
                candidates=plausible_hypotheses,
            )

            # Convert average compatibility into accumulated fit.
            region_fit = duration * best_score

            # Every region after the first introduces a boundary.
            penalty = boundary_penalty if start > 0 else 0.0

            objective = (
                previous_path[0] + region_fit - penalty
            )

            proposed_regions = previous_path[1] + (region,)
            current_best = best_paths[end]

            if (
                current_best is None
                or objective > current_best[0] + 1e-9
                or (
                    abs(objective - current_best[0]) <= 1e-9
                    and (
                        len(proposed_regions) < len(current_best[1])
                        or (
                            len(proposed_regions) == len(current_best[1])
                            and proposed_regions[-1].start_event_index
                            > current_best[1][-1].start_event_index
                        )
                    )
                )
            ):
                best_paths[end] = (
                    objective,
                    proposed_regions,
                )

    final_path = best_paths[event_count]

    return final_path[1] if final_path is not None else ()


def compare_tonal_regions(
    events: tuple[HarmonicEvent, ...],
    previous_region: TonalRegion,
    next_region: TonalRegion,
) -> RegionKeyComparison | None:
    """Compare the leading keys across two consecutive tonal regions."""

    if not previous_region.candidates or not next_region.candidates:
        return None

    previous_events = events[
        previous_region.start_event_index:
        previous_region.end_event_index
    ]

    next_events = events[
        next_region.start_event_index:
        next_region.end_event_index
    ]

    previous_key = previous_region.candidates[0].key
    next_key = next_region.candidates[0].key

    previous_key_before = score_harmony_events(
        previous_events, previous_key
    )
    previous_key_after = score_harmony_events(
        next_events, previous_key
    )

    next_key_before = score_harmony_events(
        previous_events, next_key
    )
    next_key_after = score_harmony_events(
        next_events, next_key
    )

    scores = (
        previous_key_before,
        previous_key_after,
        next_key_before,
        next_key_after,
    )

    if any(score is None for score in scores):
        return None

    return RegionKeyComparison(
        previous_key=previous_key,
        next_key=next_key,
        previous_key_before=previous_key_before,
        previous_key_after=previous_key_after,
        next_key_before=next_key_before,
        next_key_after=next_key_after,
    )

def calculate_modulation_evidence(
    comparison: RegionKeyComparison,
) -> ModulationEvidence:
    """Calculate changes in relative key compatibility between regions."""

    previous_key_fit_change = (
        comparison.previous_key_after
        - comparison.previous_key_before
    )

    next_key_fit_change = (
        comparison.next_key_after
        - comparison.next_key_before
    )

    relative_advantage_before = (
        comparison.next_key_before
        - comparison.previous_key_before
    )

    relative_advantage_after = (
        comparison.next_key_after
        - comparison.previous_key_after
    )

    relative_advantage_change = (
        relative_advantage_after
        - relative_advantage_before
    )

    return ModulationEvidence(
        previous_key=comparison.previous_key,
        next_key=comparison.next_key,
        previous_key_fit_change=previous_key_fit_change,
        next_key_fit_change=next_key_fit_change,
        relative_advantage_before=relative_advantage_before,
        relative_advantage_after=relative_advantage_after,
        relative_advantage_change=relative_advantage_change,
    )

def analyse_modulation_context(
    events: tuple[HarmonicEvent, ...],
    next_region: TonalRegion,
    compatibility: ModulationEvidence,
    dominant_resolutions: tuple[DominantResolution, ...],
    tonicisations: tuple[Tonicisation, ...],
) -> ModulationContextEvidence:
    """Gather additional harmonic evidence for a possible modulation."""

    region_events = events[
        next_region.start_event_index:
        next_region.end_event_index
    ]

    early_previous_fit = None
    early_next_fit = None
    late_previous_fit = None
    late_next_fit = None

    if len(region_events) >= 2:
        total_duration = sum(
            event.duration for event in region_events
        )

        if total_duration > 0:
            cumulative_duration = 0.0
            split_index = 1

            split_index = min(
                range(1, len(region_events)),
                key=lambda index: abs(
                    sum(
                        event.duration
                        for event in region_events[:index]
                    )
                    - total_duration / 2
                ),
            )

            early_events = region_events[:split_index]
            late_events = region_events[split_index:]

            early_previous_fit = score_harmony_events(
                early_events,
                compatibility.previous_key,
            )
            early_next_fit = score_harmony_events(
                early_events,
                compatibility.next_key,
            )

            late_previous_fit = score_harmony_events(
                late_events,
                compatibility.previous_key,
            )
            late_next_fit = score_harmony_events(
                late_events,
                compatibility.next_key,
            )

    next_tonic_pitch_class = build_scale_pitch_classes(
        compatibility.next_key.tonic,
        (0,),
    )[0]

    relevant_resolutions = tuple(
        resolution.from_event_index
        for resolution in dominant_resolutions
        if (
            next_region.start_event_index
            <= resolution.to_event_index
            < next_region.end_event_index
            and events[resolution.to_event_index].chord.root_pitch_class
            == next_tonic_pitch_class
        )
    )

    relevant_tonicisations = tuple(
        tonicisation.resolution_event_index
        for tonicisation in tonicisations
        if (
            tonicisation.target_key.mode == compatibility.next_key.mode
            and build_scale_pitch_classes(
                tonicisation.target_key.tonic,
                (0,),
            )[0] == next_tonic_pitch_class
            and next_region.start_event_index
            <= tonicisation.resolution_event_index
            < next_region.end_event_index
        )
    )

    return ModulationContextEvidence(
        compatibility=compatibility,
        dominant_resolution_indices=relevant_resolutions,
        tonicisation_indices=relevant_tonicisations,
        early_previous_key_fit=early_previous_fit,
        early_next_key_fit=early_next_fit,
        late_previous_key_fit=late_previous_fit,
        late_next_key_fit=late_next_fit,
    )

def assess_modulation_context(
    context: ModulationContextEvidence,
    previous_region: TonalRegion,
    next_region: TonalRegion,
) -> ModulationAssessment:
    """Decide whether the evidence supports a genuine modulation."""

    compatibility = context.compatibility

    previous_key = compatibility.previous_key
    next_key = compatibility.next_key

    evidence = []

    if previous_key == next_key:
        return ModulationAssessment(
            from_region_index=0,
            to_region_index=1,
            previous_key=previous_key,
            next_key=next_key,
            status="not_modulation",
            evidence=("leading_keys_are_identical",),
        )

    # Check whether the leading key of either region remains a
    # plausible candidate in the other region.
    previous_candidates = {
        hypothesis.key
        for hypothesis in previous_region.candidates
    }

    next_candidates = {
        hypothesis.key
        for hypothesis in next_region.candidates
    }

    ambiguous_candidates = (
        next_key in previous_candidates
        and previous_key in next_candidates
    )

    if ambiguous_candidates:
        evidence.append("both_leading_keys_remain_plausible")

    # Measure the change in relative compatibility.
    strong_compatibility_shift = (
        compatibility.relative_advantage_after >= 0.10
        and compatibility.relative_advantage_change >= 0.15
        and compatibility.previous_key_fit_change <= -0.05
        and compatibility.next_key_fit_change >= 0.05
    )

    if compatibility.previous_key_fit_change <= -0.05:
        evidence.append("previous_key_fit_declines")

    if compatibility.next_key_fit_change >= 0.05:
        evidence.append("next_key_fit_improves")

    if compatibility.relative_advantage_change >= 0.15:
        evidence.append("substantial_relative_key_advantage_change")

    if compatibility.relative_advantage_after >= 0.10:
        evidence.append("next_key_has_clearer_compatibility")

    # Check whether the later part of the new region continues
    # to favour the new key.
    early_advantage = None
    late_advantage = None

    if (
        context.early_previous_key_fit is not None
        and context.early_next_key_fit is not None
    ):
        early_advantage = (
            context.early_next_key_fit
            - context.early_previous_key_fit
        )

    if (
        context.late_previous_key_fit is not None
        and context.late_next_key_fit is not None
    ):
        late_advantage = (
            context.late_next_key_fit
            - context.late_previous_key_fit
        )

    persistent_support = (
        late_advantage is not None
        and late_advantage >= 0.05
        and (
            early_advantage is None
            or late_advantage >= early_advantage - 0.05
        )
    )

    if persistent_support:
        evidence.append("new_key_remains_supported_in_later_harmony")

    # A dominant resolution or tonicisation towards the new tonic
    # provides additional evidence, but is not compulsory.
    cadential_support = (
        bool(context.dominant_resolution_indices)
        or bool(context.tonicisation_indices)
    )

    if context.dominant_resolution_indices:
        evidence.append("dominant_resolution_to_new_tonic")

    if context.tonicisation_indices:
        evidence.append("tonicisation_towards_new_key")

    if not cadential_support:
        evidence.append("no_detected_cadential_support")

    # Confirm only when the compatibility shift is substantial,
    # the new key persists, and the evidence is not strongly ambiguous.
    confirmed = (
        strong_compatibility_shift
        and persistent_support
        and not ambiguous_candidates
        and (
            cadential_support
            or compatibility.relative_advantage_after >= 0.25
        )
    )

    if confirmed:
        status = "confirmed"
    elif (
        strong_compatibility_shift
        or (
            compatibility.relative_advantage_change >= 0.10
            and compatibility.relative_advantage_after >= 0.05
        )
    ):
        status = "possible"
    else:
        status = "not_modulation"

    return ModulationAssessment(
        from_region_index=0,
        to_region_index=1,
        previous_key=previous_key,
        next_key=next_key,
        status=status,
        evidence=tuple(evidence),
    )

def analyse_modulation_assessments(
    events: tuple[HarmonicEvent, ...],
    tonal_regions: tuple[TonalRegion, ...],
    dominant_resolutions: tuple[DominantResolution, ...],
    tonicisations: tuple[Tonicisation, ...],
) -> tuple[ModulationAssessment, ...]:
    """Assess every boundary between consecutive tonal regions."""

    assessments = []

    for region_index in range(len(tonal_regions) - 1):
        previous_region = tonal_regions[region_index]
        next_region = tonal_regions[region_index + 1]

        comparison = compare_tonal_regions(
            events,
            previous_region,
            next_region,
        )

        if comparison is None:
            continue

        compatibility = calculate_modulation_evidence(
            comparison,
        )

        context = analyse_modulation_context(
            events,
            next_region,
            compatibility,
            dominant_resolutions,
            tonicisations,
        )

        assessment = assess_modulation_context(
            context,
            previous_region,
            next_region,
        )

        # Replace the local region indices with their actual positions.
        assessment = ModulationAssessment(
            from_region_index=region_index,
            to_region_index=region_index + 1,
            previous_key=assessment.previous_key,
            next_key=assessment.next_key,
            status=assessment.status,
            evidence=assessment.evidence,
        )

        assessments.append(assessment)

    return tuple(assessments)


def score_preceding_harmony(
    events: tuple[HarmonicEvent, ...],
    surrounding_key: CandidateKey,
    before_index: int,
    max_events: int = 2,
) -> tuple[float | None, tuple[int, ...]]:
    """Score the chords preceding an event against the surrounding key."""

    if before_index <= 0:
        return None, ()

    reference_section = events[before_index].section_id
    preceding_events = []

    for event in reversed(events[:before_index]):
        if event.section_id != reference_section:
            break

        preceding_events.append(event)

        if len(preceding_events) >= max_events:
            break

    preceding_events.reverse()

    score = score_harmony_events(
        tuple(preceding_events),
        surrounding_key,
    )

    return score, tuple(
        event.event_index for event in preceding_events
    )

def analyse_harmonic_map(
    progression: dict,
) -> HarmonicMap:
    """Perform a complete harmonic analysis of an extracted progression."""

    candidate_keys = generate_candidate_keys()

    # Convert the extracted chords into harmonic events.
    events = progression_to_harmonic_events(progression)

    # Attach interpretations and key compatibility scores.
    analysed_events = analyse_harmonic_events(
        progression,
        events,
        candidate_keys,
    )

    # Identify persistent tonal regions.
    tonal_regions = segment_tonal_regions(
        analysed_events,
        candidate_keys,
    )

    # Detect dominant resolutions and analyse what follows them.
    dominant_resolutions = analyse_dominant_resolutions(
        progression,
    )

    resolution_aftermath = analyse_dominant_aftermath(
        progression,
    )

    # Identify possible tonicisations.
    tonicisations = detect_tonicisations(
        analysed_events,
        resolution_aftermath,
    )

    modulation_assessments = analyse_modulation_assessments(
        analysed_events,
        tonal_regions,
        dominant_resolutions,
        tonicisations,
    )

    modulations = tuple(
        Modulation(
            from_region_index=assessment.from_region_index,
            to_region_index=assessment.to_region_index,
            evidence=assessment.evidence,
        )
        for assessment in modulation_assessments
        if assessment.status == "confirmed"
    )

    return HarmonicMap(
        chart_id=progression["chart_id"],
        events=analysed_events,
        tonicisations=tonicisations,
        tonal_regions=tonal_regions,
        modulations=modulations,
        dominant_resolutions=dominant_resolutions,
        resolution_aftermath=resolution_aftermath,
        modulation_assessments=modulation_assessments,
    )