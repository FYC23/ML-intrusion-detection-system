"""Synthetic flow generator for ML-IDS attack simulator.

Generates realistic feature vectors by sampling archetypes from the UNSW-NB15
training set and perturbing them with Gaussian noise (numerics) and frequency-based
sampling (categoricals). Also fabricates flow_info metadata for display.
"""

import json
import random
from pathlib import Path
from typing import Any


# Realistic port pools for flow_info fabrication
_INTERNAL_NETS = [
    "192.168.0.0/16",
    "10.0.0.0/8",
    "172.16.0.0/12",
]
_COMMON_PORTS = [80, 443, 22, 53, 8080, 8443, 21, 25, 110, 143, 993, 995, 3306, 5432, 6379, 27017]
_COMMON_SRC_PORTS = list(range(32000, 65535))  # ephemeral ports

_PROTO_TO_NAME = {6: "TCP", 17: "UDP", 1: "ICMP"}
_NAME_TO_PROTO = {"tcp": 6, "udp": 17, "icmp": 1}


class FlowGenerator:
    """Generates synthetic feature vectors and flow metadata for IDS demo.

    Loads per-class statistics from a pre-computed prototypes JSON file
    (built by scripts/build_simulator_prototypes.py).
    """

    def __init__(self, prototypes_path: str | Path):
        """Load per-class statistics from prototypes JSON.

        Args:
            prototypes_path: Path to simulator_prototypes.json.
        """
        prototypes_path = Path(prototypes_path)
        with open(prototypes_path) as f:
            data = json.load(f)

        self.classes: list[str] = data["classes"]
        self.feature_cols: list[str] = data["feature_cols"]
        self.numeric_cols: list[str] = data["numeric_cols"]
        self.categorical_cols: list[str] = data["categorical_cols"]
        self.numeric_stats: dict = data["numeric_stats"]
        self.categorical_freq: dict = data["categorical_freq"]
        self.archetypes: dict = data["archetypes"]

        # Pre-validate that all simulator classes have data
        for cls in self.classes:
            if cls not in self.numeric_stats:
                raise ValueError(f"Missing numeric_stats for class '{cls}'")
            if cls not in self.categorical_freq:
                raise ValueError(f"Missing categorical_freq for class '{cls}'")
            if cls not in self.archetypes or len(self.archetypes[cls]) == 0:
                raise ValueError(f"Missing archetypes for class '{cls}'")

    def _pick_random_ip(self, internal: bool = True) -> str:
        """Generate a random IP. internal=True for 192.168/10.x, False for public-ish."""
        if internal:
            net = random.choice(_INTERNAL_NETS)
            if net == "192.168.0.0/16":
                return f"192.168.{random.randint(0, 255)}.{random.randint(1, 254)}"
            elif net == "10.0.0.0/8":
                return f"10.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
            else:  # 172.16.0.0/12
                return f"172.{random.randint(16, 31)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
        else:
            # Public-like IP (not actually validated)
            return f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"

    def _generate_features(self, class_name: str, noise_scale: float = 1.0) -> dict:
        """Generate a synthetic feature vector for a given class.

        Algorithm:
        1. Pick a random archetype from the target class.
        2. Add Gaussian noise to each numeric feature (σ = class_std × 0.3 × noise_scale).
        3. Sample categoricals from per-class frequency distribution.
        4. Clamp all numeric features to ≥ 0.

        Args:
            class_name: Target attack class (or "normal").
            noise_scale: Multiplier for noise std (1.0 = normal, higher = more variance).

        Returns:
            Feature dict matching NFSTREAM_FEATURE_COLS.
        """
        if class_name not in self.archetypes:
            raise ValueError(f"Unknown simulator class: {class_name}. Available: {self.classes}")

        archetypes = self.archetypes[class_name]
        stats = self.numeric_stats[class_name]
        freqs = self.categorical_freq[class_name]

        # Pick a random archetype as base
        base = random.choice(archetypes)

        features = {}

        # Generate numeric features with Gaussian noise
        for col in self.numeric_cols:
            base_val = base.get(col, 0.0)
            col_stats = stats.get(col, {"mean": 0.0, "std": 0.0})
            std = col_stats["std"] * 0.3 * noise_scale

            # Add noise
            val = base_val + random.gauss(0, max(std, 0.001))
            # Clamp to ≥ 0 (duration, packets, bytes, etc. can't be negative)
            val = max(val, 0.0)
            features[col] = float(val)

        # Generate categorical features from frequency distribution
        for col in self.categorical_cols:
            col_freq = freqs.get(col, {})
            if col_freq:
                # Weighted random choice
                choices = list(col_freq.keys())
                weights = list(col_freq.values())
                val = random.choices(choices, weights=weights, k=1)[0]
            else:
                # Fallback: use archetype value or default
                val = str(base.get(col, "unknown"))

            # proto must be int; service must be str
            if col == "proto":
                try:
                    features[col] = int(val)
                except (ValueError, TypeError):
                    features[col] = 6  # default TCP
            else:
                features[col] = str(val).lower()

        return features

    def _fabricate_flow_info(self, features: dict, class_name: str) -> dict:
        """Create realistic flow metadata for display.

        Args:
            features: Generated feature vector.
            class_name: Target attack class.

        Returns:
            Flow info dict with src_ip, dst_ip, src_port, dst_port, protocol,
            src2dst_bytes, dst2src_bytes, bidirectional_duration_ms.
        """
        proto = features.get("proto", 6)

        # Source: random internal IP with ephemeral port
        src_ip = self._pick_random_ip(internal=True)
        src_port = random.choice(_COMMON_SRC_PORTS)

        # Destination: internal IP (server) with well-known port
        dst_ip = self._pick_random_ip(internal=True)
        # Pick a common port matching the protocol
        if proto == 6:  # TCP
            dst_port = random.choice([80, 443, 22, 21, 25, 8080, 8443, 3306, 5432])
        elif proto == 17:  # UDP
            dst_port = random.choice([53, 123, 161, 514])
        else:
            dst_port = 0

        # Byte counts from features
        sbytes = int(features.get("sbytes", 0))
        dbytes = int(features.get("dbytes", 0))

        # Duration from features (seconds → ms)
        dur_s = features.get("dur", 0.0)
        dur_ms = int(dur_s * 1000)

        flow_info = {
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "protocol": int(proto),
            "src2dst_bytes": sbytes,
            "dst2src_bytes": dbytes,
            "bidirectional_duration_ms": dur_ms,
        }

        # For attack classes, make destination look like a server under attack
        if class_name != "normal":
            # Attackers often hit well-known ports
            if random.random() < 0.5:
                flow_info["dst_port"] = random.choice([80, 443, 22, 3306, 8080])

        return flow_info

    def generate_normal(self) -> tuple[dict, dict]:
        """Generate a normal-traffic feature vector + flow_info."""
        features = self._generate_features("normal", noise_scale=1.0)
        flow_info = self._fabricate_flow_info(features, "normal")
        return features, flow_info

    def generate_attack(self, class_name: str) -> tuple[dict, dict]:
        """Generate an attack feature vector + flow_info for a specific class.

        Args:
            class_name: Attack class name (e.g., "dos", "fuzzers").

        Returns:
            Tuple of (features_dict, flow_info_dict).
        """
        if class_name == "normal":
            return self.generate_normal()
        features = self._generate_features(class_name, noise_scale=1.0)
        flow_info = self._fabricate_flow_info(features, class_name)
        return features, flow_info

    def generate_near_miss(self, class_name: str) -> tuple[dict, dict]:
        """Generate a borderline attack with confidence expected ~0.4-0.6.

        Increases noise_scale to blur the class signature, making it harder
        for the model to confidently classify. Also biases features toward
        normal-class archetypes to reduce confidence.

        Args:
            class_name: Attack class name.

        Returns:
            Tuple of (features_dict, flow_info_dict).
        """
        if class_name == "normal":
            return self.generate_normal()

        # Mix: 60% attack archetype, 40% normal archetype, high noise
        attack_features = self._generate_features(class_name, noise_scale=1.5)
        normal_features = self._generate_features("normal", noise_scale=2.0)

        # Blend: use attack for most features, inject some normal values
        features = {}
        for col in self.feature_cols:
            if col in self.numeric_cols and random.random() < 0.3:
                features[col] = normal_features[col]
            else:
                features[col] = attack_features[col]

        flow_info = self._fabricate_flow_info(features, class_name)
        return features, flow_info
