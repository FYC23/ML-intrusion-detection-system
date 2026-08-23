"""Pre-scripted attack sequences and auto-mix logic for the IDS simulator."""

import random
import time
from typing import Any, Callable

from src.simulator.generator import FlowGenerator
from src.inference.engine import InferenceEngine

# Order in which auto-mix cycles through attack types
ATTACK_CYCLE = ["fuzzers", "dos", "exploits", "generic", "reconnaissance"]

# Base gap: normal flows before each attack (randomized ±2)
GAP_PATTERN = {
    "fuzzers": 4,
    "dos": 5,
    "exploits": 3,
    "generic": 6,
    "reconnaissance": 4,
}

# Probability of inserting a near-miss instead of a full attack (~15%)
NEAR_MISS_PROB = 0.15


class ScenarioRunner:
    """Runs pre-scripted sequences of normal + attack flows.

    Wires FlowGenerator → InferenceEngine → callback, enabling the
    auto-mix loop and manual single-attack triggers.
    """

    def __init__(self, generator: FlowGenerator, engine: InferenceEngine):
        self.generator = generator
        self.engine = engine

        # Accumulated stats for periodic broadcast
        self.stats = {
            "total_flows": 0,
            "normal_flows": 0,
            "attack_flows": 0,
            "alerts_fired": 0,
            "alert_counts": {cls: 0 for cls in ATTACK_CYCLE},
        }

    def _process_flow(self, features: dict, flow_info: dict) -> dict:
        """Run inference and update stats. Returns full result dict."""
        result = self.engine.predict(features)

        self.stats["total_flows"] += 1
        if result["is_attack"]:
            self.stats["attack_flows"] += 1
        else:
            self.stats["normal_flows"] += 1

        if result["alert"]:
            self.stats["alerts_fired"] += 1
            cls = result["class_name"]
            if cls in self.stats["alert_counts"]:
                self.stats["alert_counts"][cls] += 1

        return result

    def reset_stats(self) -> None:
        """Reset accumulated statistics to zero."""
        self.stats = {
            "total_flows": 0,
            "normal_flows": 0,
            "attack_flows": 0,
            "alerts_fired": 0,
            "alert_counts": {cls: 0 for cls in ATTACK_CYCLE},
        }

    def single_attack(self, class_name: str) -> dict:
        """Generate and predict a single attack, return full result + flow_info.

        Args:
            class_name: Attack class name (e.g., "dos").

        Returns:
            dict with keys: result (prediction), features, flow_info.
        """
        if class_name == "normal":
            features, flow_info = self.generator.generate_normal()
        else:
            features, flow_info = self.generator.generate_attack(class_name)

        result = self._process_flow(features, flow_info)
        return {
            "result": result,
            "features": features,
            "flow_info": flow_info,
        }

    def single_near_miss(self, class_name: str) -> dict:
        """Generate a borderline attack (expected to fall below threshold).

        Args:
            class_name: Attack class name.

        Returns:
            dict with keys: result, features, flow_info.
        """
        features, flow_info = self.generator.generate_near_miss(class_name)
        result = self._process_flow(features, flow_info)
        return {
            "result": result,
            "features": features,
            "flow_info": flow_info,
        }

    def auto_mix_loop(
        self,
        speed: float = 1.0,
        callback: Callable[[str, dict], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> None:
        """Endless loop: normal traffic punctuated by periodic attacks.

        Cycles through attack types with randomized normal-flow gaps between.
        Occasional near-misses (~15% of attack slots) to demonstrate threshold gate.

        Args:
            speed: Flow rate multiplier. 1.0 ≈ 1 flow/sec, 2.0 ≈ 2 flows/sec.
            callback: Called as callback(event_type, data) for each flow/alert/stats.
            stop_flag: Callable returning True to stop the loop.
        """
        cycle_idx = 0
        flows_since_stats = 0
        stats_interval = 25  # Send stats update every ~25 flows

        while True:
            # Check stop condition
            if stop_flag and stop_flag():
                break

            # Pick next attack type
            attack_class = ATTACK_CYCLE[cycle_idx % len(ATTACK_CYCLE)]
            cycle_idx += 1

            # Randomize gap (±2 from base)
            base_gap = GAP_PATTERN.get(attack_class, 4)
            gap = max(1, base_gap + random.randint(-2, 2))

            # Generate normal flows before the attack
            for _ in range(gap):
                if stop_flag and stop_flag():
                    return

                features, flow_info = self.generator.generate_normal()
                result = self._process_flow(features, flow_info)

                if callback:
                    callback("flow", {
                        "result": result,
                        "features": features,
                        "flow_info": flow_info,
                    })
                    if result["alert"]:
                        callback("alert", {
                            "result": result,
                            "features": features,
                            "flow_info": flow_info,
                        })

                flows_since_stats += 1
                if flows_since_stats >= stats_interval:
                    if callback:
                        callback("stats", dict(self.stats))
                    flows_since_stats = 0

                # Sleep to maintain flow rate
                time.sleep(1.0 / speed)

                if stop_flag and stop_flag():
                    return

            # Decide: full attack or near-miss
            if random.random() < NEAR_MISS_PROB:
                # Near-miss: attack present but confidence below threshold
                data = self.single_near_miss(attack_class)
            else:
                data = self.single_attack(attack_class)

            if callback:
                callback("flow", data)
                if data["result"]["alert"]:
                    callback("alert", data)

            flows_since_stats += 1
            if flows_since_stats >= stats_interval:
                if callback:
                    callback("stats", dict(self.stats))
                flows_since_stats = 0

            time.sleep(1.0 / speed)
