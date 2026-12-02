"""Registry statistics from synthetic extxyz files, including pair multiplicities."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import dataset_card


CELL = 'Lattice="10 0 0 0 10 0 0 0 10"'
BASE = (("Li", 0, 0, 0), ("H", 1, 0, 0), ("Li", 0, 2, 0))


def frame(atoms=BASE, cell=CELL, pbc="T T T", labels="", forces=False):
    header = [cell, "Properties=species:S:1:pos:R:3" + (":forces:R:3" if forces else "")]
    if pbc is not None:
        header.append(f'pbc="{pbc}"')
    rows = [" ".join(map(str, atom)) + (" -3 4 0" if forces else "") for atom in atoms]
    return "\n".join([str(len(rows)), " ".join(header + [labels]), *rows, ""])


def write_size_fixture(path):
    # Four independently sized families. Adjacent cell lengths differ by
    # 0.006, second neighbours by 0.012, and all bond distances stay fixed.
    families = [(8, 11), (12, 72), (16, 4774), (32, 2652)]
    with path.open("w") as stream:
        for n, count in families:
            atoms = [("Li", a % 4, (a // 4) % 4, a // 16) for a in range(n)]
            template = frame(atoms, cell='Lattice="SIDE 0 0 0 10 0 0 0 10"',
                             forces=True, labels='energy=-1 stress="0 0 0 0 0 0 0 0 0"')
            for i in range(count):
                stream.write(template.replace("SIDE", str(10 + i*.006)))
    return families


class DatasetCardTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "source.data"
        self.out = self.root / "card.json"

    def card(self, data, *args):
        self.path.write_text(data)
        dataset_card.main([str(self.path), "--json", str(self.out), *map(str, args)])
        return json.loads(self.out.read_text())

    def test_exact_permuted_near_and_rigid_images(self):
        # Four rigidly equivalent frames, one 0.006 displacement and one 0.03.
        rigid = tuple((s, (8-y) % 10, (9+x) % 10, z) for s, x, y, z in BASE)
        def shifted(dx):
            return (BASE[0], ("H", 1 + dx, 0, 0), BASE[2])
        frames = [BASE, BASE, BASE[::-1], rigid, shifted(.006), shifted(.03)]
        stats = self.card("".join(frame(a) for a in frames))["duplicates"]
        self.assertEqual(stats["byte_identical_pairs"], 3)
        self.assertEqual(stats["tolerance"], .01)
        self.assertEqual(stats["pairs_below_tolerance"], 10)
        self.assertEqual(stats["near_only_pairs"], 7)

        self.assertEqual(stats["exact_hash_classes"], [[0, 1, 2]])
        self.assertEqual([row[:2] for row in stats["near_pairs"]],
                         [[i, j] for i in range(5) for j in range(i+1, 5)])
        self.assertAlmostEqual(stats["near_pairs"][3][2], .006)
        self.assertFalse(stats["near_pairs_truncated"])

    def test_pair_cap_preserves_counts_and_merges(self):
        data = frame() * 145
        stats = self.card(data)["duplicates"]
        self.assertEqual(stats["pairs_below_tolerance"], 145*144//2)
        self.assertEqual(stats["byte_identical_pairs"], stats["pairs_below_tolerance"])
        self.assertTrue(stats["near_pairs_truncated"])
        self.assertEqual(len(stats["near_pairs"]), 10000)
        self.assertEqual(stats["exact_hash_classes"], [list(range(145))])

    def test_noncontiguous_family_merge_and_block_support(self):
        records = []
        for length, count in [(10, 20), (12, 40), (10.08, 20), (14, 1)]:
            records.extend([frame(cell=f'Lattice="{length} 0 0 0 10 0 0 0 10"')] * count)
        groups = self.card("".join(records), "--pair-limit", 0)["grouping"]
        self.assertEqual(groups["group_id"], [0]*20 + [1]*40 + [2]*20 + [3])
        self.assertEqual(groups["group_id_merged"], [0]*20 + [1]*40 + [0]*20 + [2])
        self.assertEqual(groups["group_count_merged"], 3)
        self.assertEqual(groups["size_histogram"], {"1": 1, "20": 2, "40": 1})
        block = groups["block_structure"]
        self.assertEqual(block["period"]["value"], 20)
        self.assertEqual((block["supporting_groups"], block["supporting_frames"]), (3, 80))

    def test_cross_size_periodic_neighbours_include_self_images(self):
        one = (("Li", 0, 0, 0),)
        base = frame(one, 'Lattice="3 0 0 0 3 0 0 0 3"')
        repeat = frame(one + (("Li", 3, 0, 0),), 'Lattice="6 0 0 0 3 0 0 0 3"')
        other = frame(one + (("Li", 1, 1, 1),), 'Lattice="6 0 0 0 3 0 0 0 3"')
        card = self.card(base + other + repeat + base)
        stats = card["duplicates"]
        self.assertEqual(stats["cross_size_pairs_below_tolerance"], 2)
        self.assertEqual(stats["cross_size_pairs"], [[0, 2, 0.0], [2, 3, 0.0]])
        self.assertEqual(stats["pairs_below_tolerance"], 1)
        self.assertEqual(card["grouping"]["group_id_merged"], [0, 0, 0, 0])

        capped = self.card(base + other + repeat + base, "--pair-limit", 0)
        self.assertEqual(capped["duplicates"]["cross_size_pairs"], [])
        self.assertTrue(capped["duplicates"]["cross_size_pairs_truncated"])
        self.assertEqual(capped["duplicates"]["cross_size_pairs_below_tolerance"], 2)
        self.assertEqual(capped["grouping"]["group_id_merged"], card["grouping"]["group_id_merged"])

    def test_cross_size_channels_are_species_resolved(self):
        primitive = (("H", 0, 0, 0), ("Li", 1, 0, 0))
        repeat = primitive + tuple((s, x+3, y, z) for s, x, y, z in primitive)
        swapped = repeat[:2] + (("Li", 3, 0, 0), ("H", 4, 0, 0))
        lattice = 'Lattice="6 0 0 0 5 0 0 0 5"'
        data = (frame(primitive, 'Lattice="3 0 0 0 5 0 0 0 5"')
                + frame(repeat, lattice) + frame(swapped, lattice))
        self.assertEqual(self.card(data)["duplicates"]["cross_size_pairs"], [[0, 1, 0.]])

    def test_unimodular_change_of_lattice_basis(self):
        stats = self.card(frame() + frame(cell='Lattice="10 10 0 0 10 0 0 0 10"'))["duplicates"]
        self.assertEqual(stats["byte_identical_pairs"], 0)
        self.assertEqual(stats["pairs_below_tolerance"], 1)
        self.assertAlmostEqual(stats["near_pairs"][0][2], 0.)

    def test_mixed_pbc_retains_periodic_sublattice(self):
        atom = (("H", 0, 0, 0),)
        data = (frame(atom, 'Lattice="3 0 0 0 10 0 0 0 15"', pbc="T F F")
                + frame(atom, 'Lattice="10 0 0 0 3 0 0 0 15"', pbc="T F F"))
        self.assertEqual(self.card(data)["duplicates"]["pairs_below_tolerance"], 0)

    def test_redundant_inactive_vectors(self):
        cell = 'Lattice="3 0 0 6 0 0 0 0 0"'
        atom = (("H", 0, 0, 0),)
        stats = self.card(frame(atom, cell, pbc="T F F")*2)["duplicates"]
        self.assertEqual(stats["byte_identical_pairs"], 1)

    def test_label_sources_audit_binding_and_missing_pbc(self):
        data = frame(labels="energy=-1 free_energy=-1") + frame(labels="REF_energy=-2", pbc=None)
        card = self.card(data)
        self.assertEqual(card["labels"]["energy"]["source_keys"], {"energy": 1, "REF_energy": 1})
        self.assertEqual(card["labels"]["free_energy"]["source_keys"], {"free_energy": 1})
        self.assertEqual(card["cell"]["lattice_without_pbc_frames"], 1)
        audit = self.root / "audit.json"
        for payload in ({}, {"files": {}}, {"files": [{}]}, {"files": [{"sha256": "wrong"}]}):
            audit.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "audit"):
                dataset_card.build_card(self.path, audit=audit)

    def test_strict_metadata(self):
        path = self.root / "meta.yaml"
        for data in ("phase:\n  - key: value\n", "misspelling: some value\n"):
            path.write_text(data)
            with self.assertRaises(ValueError):
                dataset_card.metadata(path)
        path.write_text('redistribution_status: unknown\nphase:\n  - "phase: solid"\n')
        notes = self.card(frame(), "--meta", path)["provenance"]
        self.assertEqual(notes["redistribution_status"], {"value": None, "source": "missing_meta"})
        self.assertEqual(notes["phase"]["value"], ["phase: solid"])

    def test_rotated_skew_cell_and_periodic_images(self):
        cell = 'Lattice="4 0 0 1 3 0 0 .5 4"'
        rotated = 'Lattice="0 4 0 -3 1 0 -.5 0 4"'
        atoms = tuple((s, 9-y, 7+x+(4 if i == 1 else 0), z)
                      for i, (s, x, y, z) in enumerate(BASE))
        data = frame(cell=cell) + frame(atoms, rotated) + frame(atoms, rotated, pbc="F F F")
        stats = self.card(data)["duplicates"]
        self.assertEqual(stats["byte_identical_pairs"], 0)
        self.assertEqual(stats["near_only_pairs"], 1)

    def test_scalar_pbc_and_nonempty_identifier_alias(self):
        card = self.card("".join(frame(pbc="T", labels=f'trajectory_id="" traj_id={tid}')
                                 for tid in "ABA") + frame(cell="", pbc="F"))
        self.assertEqual(card["grouping"]["group_id"], [0, 1, 0, 2])
        self.assertEqual(card["grouping"]["identifier_frames"], 3)
        self.assertEqual({row["pattern"]["value"]: row["frames"] for row in card["pbc_distribution"]},
                         {"TTT": 3, "FFF": 1})

    def test_small_displacement_in_unreduced_skew_lattice(self):
        # The shortest image crosses several basis-vector translations.
        cell = 'Lattice="10 0 0 9 1 0 0 0 10"'
        data = "".join(frame((BASE[0], ("H", x, -.49, 0)), cell)
                       for x in (.5899, .5901))
        self.assertEqual(self.card(data)["duplicates"]["near_only_pairs"], 1)

    def test_strict_tolerance_and_distinct_label_fields(self):
        def bond(length):
            return frame((BASE[0], ("H", length, 0, 0)), cell="", pbc=None,
                         labels='free_energy=-5 virial="1 2 3 4 5 6"')
        card = self.card(bond(0) + bond(.009) + bond(.01))
        self.assertEqual(card["duplicates"]["near_only_pairs"], 2)
        for key in ("free_energy", "virial"):
            self.assertEqual(card["labels"][key]["frames"], 3)
        for key in ("energy", "stress"):
            self.assertEqual(card["labels"][key]["frames"], 0)

    def test_cell_pbc_coverage_ranges_and_missing(self):
        data = (frame(labels='energy=-2 stress="1 2 3 2 4 5 3 5 6"', forces=True)
                + frame(pbc="T F F", labels="energy=-1")
                + frame(cell="", pbc=None))
        card = self.card(data)
        self.assertEqual(card["structure_count"], 3)
        self.assertEqual(card["atom_count"], 9)
        self.assertEqual(card["elements"], ["H", "Li"])
        self.assertEqual(card["compositions"], [{"counts": {"H": 1, "Li": 2}, "frames": 3}])
        self.assertEqual(card["atom_count_distribution"], {"3": 3})
        self.assertEqual(card["cell"]["frames"], 2)
        self.assertAlmostEqual(card["cell"]["volume"]["value"]["min"], 1000)
        patterns = {row["pattern"]["value"]: (row["frames"], row["fraction"])
                    for row in card["pbc_distribution"]}
        self.assertEqual(patterns, {key: (1, 1/3) for key in ("TTT", "TFF", None)})
        labels = card["labels"]
        self.assertEqual([labels[k]["frames"] for k in ("energy", "forces", "stress")], [2, 1, 1])
        self.assertEqual(labels["energy"]["range"]["value"], [-2, -1])
        self.assertEqual(labels["stress"]["range"]["value"], [1, 6])
        self.assertEqual(labels["forces"]["range"]["value"], [-3, 4])
        self.assertEqual(labels["forces"]["frame_max_norm"]["value"]["max"], 5)
        self.assertEqual(labels["forces"]["frame_max_abs_component"]["value"]["max"], 4)
        missing = self.card(frame(cell="", pbc=None))
        for field in [missing["cell"]["volume"], missing["labels"]["energy"]["range"],
                      missing["processed_sha256"], missing["audit_sha256"]]:
            self.assertEqual(field, {"source": "unavailable", "value": None})
        self.assertEqual(missing["provenance"]["license"], {"source": "missing_meta", "value": None})

    def test_interleaved_trajectories_and_fallback(self):
        explicit = self.card("".join(frame(labels=f'trajectory_id="{key}"') for key in "ABBAB"))
        groups = explicit["grouping"]
        self.assertEqual(groups["group_count"], 2)
        self.assertEqual(groups["group_id"], [0, 1, 1, 0, 1])
        self.assertEqual([g["size"] for g in groups["groups"]], [2, 3])
        self.assertEqual(groups["identifier_frames"], 5)
        data = frame() * 2 + frame(cell='Lattice="12 0 0 0 10 0 0 0 10"') * 3
        groups = self.card(data)["grouping"]
        self.assertEqual(groups["identifier_frames"], 0)
        self.assertEqual(groups["group_count"], 2)
        self.assertEqual([g["size"] for g in groups["groups"]], [2, 3])

    def test_metadata_and_artifact_digests(self):
        meta = self.root / "notes.yaml"
        meta.write_text('citation: "Study #1" # retained hash in quotes\nlicense: CC0\n'
                        'convergence_settings:\n  energy: 0.001\n')
        processed = self.root / "processed"
        processed.write_bytes(b"processed\x00")
        audit = self.root / "audit.json"
        data = frame()
        digest = hashlib.sha256(data.encode()).hexdigest()
        audit.write_text(json.dumps({"files": [{"sha256": digest}]}))
        card = self.card(data, "--meta", meta, "--processed", processed, "--audit", audit)
        self.assertEqual(card["original_sha256"]["value"], digest)
        for key, path in [("audit_sha256", audit), ("processed_sha256", processed)]:
            self.assertEqual(card[key]["value"], hashlib.sha256(path.read_bytes()).hexdigest())
        provenance = card["provenance"]
        self.assertEqual(provenance["citation"], {"source": "meta", "value": "Study #1"})
        self.assertEqual(provenance["convergence_settings"]["value"], {"energy": .001})
        meta.write_text(json.dumps({"license": "CC0", "temperature": 0}))
        self.assertEqual(self.card(data, "--meta", meta)["provenance"]["temperature"]["value"], 0)

    def test_multiline_yaml_provenance(self):
        meta = self.root / "source.yml"
        meta.write_text("citation: >-\n  First author,\n  dataset DOI.\n"
                        "provenance: |\n  Run #1\n  Run #2\n"
                        "phase:\n  - solid\n  - liquid # mixed dataset\n")
        notes = self.card(frame(), "--meta", meta)["provenance"]
        self.assertEqual(notes["citation"]["value"], "First author, dataset DOI.")
        self.assertEqual(notes["provenance"]["value"], "Run #1\nRun #2\n")
        self.assertEqual(notes["phase"]["value"], ["solid", "liquid"])

    def test_processed_directory_commits_to_names_and_contents(self):
        split = self.root / "split"
        split.mkdir()
        (split / "train").write_bytes(b"one")
        (split / "test").write_bytes(b"two")
        expected = hashlib.sha256()
        for name, data in [(b"test", b"two"), (b"train", b"one")]:
            expected.update(len(name).to_bytes(8, "big") + name + hashlib.sha256(data).digest())
        self.assertEqual(self.card(frame(), "--processed", split)["processed_sha256"],
                         {"value": expected.hexdigest(), "source": "processed_tree"})

    def test_byte_identical_cli_runs(self):
        self.path.write_text(frame() + frame(BASE[::-1]))
        outs = []
        for seed in ("17", "31"):
            md = self.root / "card.md"
            subprocess.run([sys.executable, "-B", dataset_card.__file__, self.path, "--json",
                            self.out, "--md", md], check=True,
                           env=dict(os.environ, PYTHONHASHSEED=seed))
            outs.append((self.out.read_bytes(), md.read_bytes()))
        self.assertEqual(outs[0], outs[1])

    def test_7509_distinct_frames(self):
        families = write_size_fixture(self.path)
        card = dataset_card.build_card(self.path)
        self.assertEqual(card["cell"]["lattice_without_pbc_frames"], 0)
        self.assertEqual(card["atom_count_distribution"], dict(families))
        self.assertEqual(card["pbc_distribution"], [
            {"pattern": {"source": "file", "value": "TTT"}, "frames": 7509, "fraction": 1.0}])
        self.assertEqual(card["grouping"]["group_count_merged"], len(families))
        self.assertEqual(card["duplicates"]["cross_size_pairs_below_tolerance"], 0)
        self.assertEqual(card["structure_count"], 7509)
        self.assertEqual(card["atom_count"], sum(n*count for n, count in families))
        self.assertEqual(card["duplicates"]["byte_identical_pairs"], 0)
        self.assertEqual(card["duplicates"]["near_only_pairs"], 7509 - len(families))
        self.assertEqual([g["size"] for g in card["grouping"]["groups"]],
                         [count for n, count in families])
