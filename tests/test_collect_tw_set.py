from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import collect_tw_set as tw_col
import merge_tw_shards as tw_merge
import verify_tw_jp_db
from labyrinth_nn.active_mining.identity import sha256_file
from labyrinth_nn.catalog.schema import (
    EnemyEntry,
    FeatureCatalog,
    GuildEntry,
    QuestEntry,
    RelicEntry,
    ScoreSettings,
    UNIT_MECH_FLAG_NAMES,
    UNIT_MECH_V2_FLAG_NAMES,
    UnitEntry,
)
from labyrinth_nn.data.probe_simulator import run_probe
from labyrinth_nn.data.sampler import HighScoreSampler, is_high_rng_enemy_unit_id
from labyrinth_nn.data.sim_client import (
    DIFFICULTY_ENVIRONMENT_ENEMY_IDS,
    RELIC_EFFECT_ENEMY_ID,
    SimClient,
    SimulationConfig,
    SimulationTimeoutError,
)


def _make_tw_synthetic_catalog() -> FeatureCatalog:
    """Build a compact synthetic TW D7-D10 catalog matching schema.py & real TW quest_id patterns."""
    unit_ids = [
        *[100101 + i * 100 for i in range(21)],
        136501, 136901, 138901, 139801, 140301, 140501,
    ]  # 27 units (>= 26 for inventory_boundaries probe)
    all_mech_names = (*UNIT_MECH_FLAG_NAMES, *UNIT_MECH_V2_FLAG_NAMES)
    units: dict[int, UnitEntry] = {}
    for idx, uid in enumerate(unit_ids):
        mf = {name: False for name in all_mech_names}
        if idx % 3 == 0:
            mf["tp_battery_ally"] = True
            mf["action_speed_buff"] = True
        if idx % 3 == 1:
            mf["heal_or_regen"] = True
            mf["barrier_shield"] = True
        if idx % 4 == 0:
            mf["pdef_down"] = True
            mf["atk_buff_ally"] = True
        if idx % 4 == 2:
            mf["mdef_down"] = True
            mf["magic_buff_ally"] = True
        units[uid] = UnitEntry(
            unit_id=uid,
            name=f"TW_Unit_{uid}",
            search_area_width=120 + idx * 30,
            atk_type=1 if idx % 2 == 0 else 2,
            talent_id=(idx % 5) + 1,
            role_id=(idx % 8) + 1,
            npc_enhance_id=1002 if idx % 2 == 0 else 1001,
            has_6star=(idx % 2 == 0),
            has_ue1=True,
            has_ue2=(idx % 3 == 0),
            has_labyrinth_replace=(uid in (138901, 139801, 140501) or idx == 0),
            panel_hp=50000.0 + idx * 1000.0,
            panel_atk=12000.0,
            panel_magic_str=12000.0,
            panel_def=600.0,
            panel_magic_def=600.0,
            mech_flags=mf,
            static_feats=[0.1] * 36,
        )

    enemies: dict[int, EnemyEntry] = {}
    enemy_specs = [
        (51000101, 200101, "一般敵人A", 120000, False),
        (51000102, 200102, "一般敵人B", 130000, False),
        (51000201, 261001, "機甲‧遠古遺物", 350000, False),
        (51000301, 322702, "雙子EX", 450000, False),
        (51000401, 310308, "反逆獸EX", 500000, False),
        (51000501, 305101, "區域Boss", 800000, True),
    ]
    for eid, euid, name, hp, is_boss in enemy_specs:
        enemies[eid] = EnemyEntry(
            enemy_id=eid,
            unit_id=euid,
            name=name,
            level=250,
            hp=hp,
            virtual_hp=hp,
            atk=15000,
            magic_str=12000,
            physical_def=800,
            magic_def=700,
            dodge=10,
            accuracy=100,
            resist_status_id=0,
            is_boss_unit=is_boss,
            static_feats=[0.2] * 14,
        )
    for d in (7, 8, 9, 10):
        env_id = 770900001 + d * 100
        enemies[env_id] = EnemyEntry(
            enemy_id=env_id,
            unit_id=env_id,
            name=f"D{d}環境敵",
            level=1,
            hp=99999999,
            virtual_hp=99999999,
            atk=0,
            magic_str=0,
            physical_def=9999,
            magic_def=9999,
            dodge=0,
            accuracy=0,
            resist_status_id=0,
            static_feats=[0.0] * 14,
        )

    quests: dict[int, QuestEntry] = {}
    for diff in (7, 8, 9, 10):
        suf = diff - 5
        lt = 85 if diff == 10 else 90
        for area_i, mid in ((1, 137), (2, 145)):
            qid = 51000000 + mid * 100 + suf
            quests[qid] = QuestEntry(
                quest_id=qid,
                wave_group_id=qid,
                quest_type=1,
                area=area_i,
                limit_time=lt,
                reward_id=1,
                enemy_ids=[51000101, 51000102],
                wave_total_hp=250000,
                canonical_wave_sig=f"normal_d{diff}_a{area_i}",
                bucket="normal",
                is_difficulty5_boss=False,
                quest_name=f"普通關_D{diff}_A{area_i}",
            )
        qid_oex = 51000000 + 213 * 100 + suf
        quests[qid_oex] = QuestEntry(
            quest_id=qid_oex,
            wave_group_id=qid_oex,
            quest_type=2,
            area=3,
            limit_time=lt,
            reward_id=1,
            enemy_ids=[51000401],
            wave_total_hp=500000,
            canonical_wave_sig=f"other_ex_d{diff}",
            bucket="other_ex",
            is_difficulty5_boss=False,
            quest_name=f"EX關_D{diff}",
        )
        qid_rex = 51000000 + 214 * 100 + suf
        quests[qid_rex] = QuestEntry(
            quest_id=qid_rex,
            wave_group_id=qid_rex,
            quest_type=2,
            area=4,
            limit_time=lt,
            reward_id=1,
            enemy_ids=[51000201],
            wave_total_hp=350000,
            canonical_wave_sig=f"robot_ex_d{diff}",
            bucket="robot_ex",
            is_difficulty5_boss=False,
            quest_name=f"機甲EX_D{diff}",
        )
        qid_dex = 51000000 + 215 * 100 + suf
        quests[qid_dex] = QuestEntry(
            quest_id=qid_dex,
            wave_group_id=qid_dex,
            quest_type=2,
            area=4,
            limit_time=lt,
            reward_id=1,
            enemy_ids=[51000301],
            wave_total_hp=450000,
            canonical_wave_sig=f"dual_ex_d{diff}",
            bucket="special_dual_ex",
            is_difficulty5_boss=False,
            quest_name=f"雙子EX_D{diff}",
        )
        boss_mid_base = 321 + (diff - 6) * 5
        qid_b3 = 51000000 + (boss_mid_base + 2) * 100 + 1
        quests[qid_b3] = QuestEntry(
            quest_id=qid_b3,
            wave_group_id=qid_b3,
            quest_type=3,
            area=3,
            limit_time=lt,
            reward_id=1,
            enemy_ids=[51000501],
            wave_total_hp=800000,
            canonical_wave_sig=f"boss3_d{diff}",
            bucket="boss_3f_d5",
            is_difficulty5_boss=True,
            quest_name=f"3F首領_D{diff}",
        )
        qid_b5 = 51000000 + (boss_mid_base + 4) * 100 + 1
        quests[qid_b5] = QuestEntry(
            quest_id=qid_b5,
            wave_group_id=qid_b5,
            quest_type=3,
            area=5,
            limit_time=lt,
            reward_id=1,
            enemy_ids=[51000501],
            wave_total_hp=800000,
            canonical_wave_sig=f"boss5_d{diff}",
            bucket="boss_5f_d5",
            is_difficulty5_boss=True,
            quest_name=f"5F首領_D{diff}",
        )

    relics: dict[int, RelicEntry] = {}
    for i in range(1, 10):
        rid = 10000 + i
        relics[rid] = RelicEntry(
            relic_id=rid,
            name=f"會心遺物{i}",
            rarity=3,
            relic_mark_id=3,
            relic_mark_count=2,
            price=400,
            effect_description="會心提升",
            static_feats=[0.0] * 14,
        )
    relics[40014] = RelicEntry(
        relic_id=40014,
        name="週期遺物40014",
        rarity=3,
        relic_mark_id=1,
        relic_mark_count=1,
        price=400,
        effect_description="每隔10秒發動效果",
        static_feats=[0.0] * 14,
    )
    relics[50001] = RelicEntry(
        relic_id=50001,
        name="持有角色增傷遺物",
        rarity=3,
        relic_mark_id=4,
        relic_mark_count=1,
        price=500,
        effect_description="依持有角色數提升攻擊",
        owned_unit_scaling=True,
        static_feats=[0.0] * 14,
    )
    relics[50002] = RelicEntry(
        relic_id=50002,
        name="復活遺物",
        rarity=3,
        relic_mark_id=3,
        relic_mark_count=1,
        price=500,
        effect_description="復活",
        is_revive=True,
        static_feats=[0.0] * 14,
    )
    relics[50003] = RelicEntry(
        relic_id=50003,
        name="金幣增傷遺物",
        rarity=3,
        relic_mark_id=5,
        relic_mark_count=1,
        price=500,
        effect_description="依金幣數量提升攻擊",
        gold_scaling=True,
        static_feats=[0.0] * 14,
    )

    cat = FeatureCatalog(
        schema_version=2,
        db_version="tw_620030",
        db_sha256="a" * 64,
        catalog_sha256="",
        max_area=5,
        max_difficulty=10,
        units=units,
        enemies=enemies,
        quests=quests,
        relics=relics,
        guilds={0: GuildEntry(guild_id=0, guild_name="None", guild_master_id=0, add_relic_id=0)},
        score_settings=ScoreSettings(),
        enhance_node_ids=list(range(1, 82)),
        environment_enemy_ids=[770900701, 770900801, 770900901, 770901001, 770999901],
        ex_disambiguation_index={},
    )
    cat.catalog_sha256 = cat.compute_sha256()
    return cat


class _MockTwSimServer:
    """Thread-safe in-process mock PCRCalculatorServer supporting pure SET + PR #261 EnemyHpSnapshots."""

    def __init__(
        self,
        catalog: FeatureCatalog,
        *,
        break_d10_timer: bool = False,
        break_enhance_delta: bool = False,
        ignore_difficulty: bool = False,
        force_d10_fast_win: bool = False,
        fail_quest_ids: set[int] | None = None,
    ):
        self.catalog = catalog
        self.break_d10_timer = break_d10_timer
        self.break_enhance_delta = break_enhance_delta
        self.ignore_difficulty = ignore_difficulty
        self.force_d10_fast_win = force_d10_fast_win
        self.fail_quest_ids: set[int] = set(fail_quest_ids or ())
        self.lock = threading.Lock()
        self.seen_payloads: list[dict[str, Any]] = []
        self._rand_counter = 800000
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_MockTwSimServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, list):
                    self.send_response(400)
                    self.end_headers()
                    return
                if not body:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b"[]")
                    return

                with parent.lock:
                    parent.seen_payloads.extend(body)

                responses = []
                for req in body:
                    qid_req = int(req.get("LabyrinthQuestId", 0))
                    if qid_req in parent.fail_quest_ids:
                        responses.append({"Success": False, "Message": f"injected failure for quest {qid_req}"})
                        continue
                    settings = req.get("Settings") or {}
                    fixed = bool(settings.get("UseFixedRandomSeed", False))
                    if fixed:
                        seed = int(settings.get("RandomSeed", 1))
                    else:
                        with parent.lock:
                            parent._rand_counter += 1
                            seed = parent._rand_counter

                    diff = int(req.get("LabyrinthDifficulty", 10))
                    eff_diff = 7 if parent.ignore_difficulty else diff
                    battle_time = int(req.get("BattleTime", 90))
                    team = sorted(int(u["unitId"]) for u in req.get("PlayerList", []))
                    guild_enemies = [int(e) for e in req.get("GuildEnemyList", [])]
                    enhance_nodes = list(req.get("LabyrinthEnhancedNodeIds", []))
                    relics = sorted(int(r) for r in req.get("LabyrinthRelicIds", []))
                    owned_cnt = len(req.get("LabyrinthOwnedUnitIds", []))
                    gold = int(req.get("LabyrinthAlphaRupee", 0))
                    is_set = bool(req.get("IsSetMode", False))
                    is_auto = bool(req.get("IsAutoMode", False))
                    env_id = 770900001 + diff * 100

                    init_hps = [int(parent.catalog.enemies[eid].hp) for eid in guild_enemies]
                    total_init_hp = max(1, sum(init_hps))
                    limit_frames = battle_time * 60

                    h = int(
                        hashlib.sha256(
                            f"{eff_diff}|{team}|{guild_enemies}|{relics}|{seed}|{is_set}|{is_auto}".encode("utf-8")
                        ).hexdigest()[:8],
                        16,
                    )
                    use_81 = len(enhance_nodes) > 41
                    enhance_bonus = 0 if parent.break_enhance_delta else (420 if use_81 else 0)
                    relic_bonus = 0
                    if 50003 in relics and gold >= 10000:
                        relic_bonus += 180
                    if 50001 in relics and owned_cnt >= 25:
                        relic_bonus += 150
                    mode_bonus = 110 if is_set and not is_auto else 0

                    if battle_time == 85 and parent.force_d10_fast_win:
                        result = 0
                        frames = 600
                        rem_frac = 0.0
                    elif battle_time == 85 and parent.break_d10_timer:
                        result = 2
                        frames = 5400  # Deliberately violates 85s <= 5100 frames
                        rem_frac = 0.25
                    else:
                        # Non-win ratio on boss/hard or deterministic loss branch so damage_ratio probes exercise partial HP
                        base_frames = 2200 + (eff_diff - 7) * 320 - enhance_bonus - relic_bonus - mode_bonus + (h % 380)
                        if guild_enemies == [51000501] and (eff_diff >= 9 or battle_time == 85) and not (50003 in relics and gold >= 10000):
                            result = 2
                            frames = limit_frames
                            rem_frac = max(0.05, min(0.85, 0.45 + (eff_diff - 7) * 0.08 - (enhance_bonus + relic_bonus + mode_bonus) / 2500.0))
                        elif base_frames < limit_frames - 200 and (h % 4 != 0):
                            result = 0
                            frames = max(300, base_frames)
                            rem_frac = 0.0
                        else:
                            result = 2 if (h % 2 == 0) else 1
                            frames = limit_frames if result == 2 else max(600, limit_frames - 500)
                            rem_frac = max(0.08, min(0.85, 0.35 + (eff_diff - 7) * 0.06 - (enhance_bonus + relic_bonus + mode_bonus) / 2500.0))

                    snapshots = []
                    total_final = 0
                    for slot, (eid, ihp) in enumerate(zip(guild_enemies, init_hps, strict=True)):
                        fhp = 0 if result == 0 else max(1, int(round(ihp * rem_frac)))
                        total_final += fhp
                        snapshots.append({"Slot": slot, "EnemyId": eid, "InitialMaxHp": ihp, "FinalHp": fhp})
                    snapshots.append({
                        "Slot": len(guild_enemies),
                        "EnemyId": env_id,
                        "InitialMaxHp": 99999999,
                        "FinalHp": 99999999,
                    })
                    dmg = max(0, total_init_hp - total_final)
                    responses.append({
                        "Result": result,
                        "BattleFrames": frames,
                        "TotalDamage": dmg,
                        "CurrentSeed": seed,
                        "EnemyList": [],
                        "Validation": {"EnemyHpSnapshots": snapshots},
                    })

                out_bytes = json.dumps(responses).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out_bytes)))
                self.end_headers()
                self.wfile.write(out_bytes)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __exit__(self, *_exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class TestTwSimClientAndSampler(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = _make_tw_synthetic_catalog()
        self.profile = json.loads((ROOT / "configs" / "sim_profile_tw_set.json").read_text(encoding="utf-8"))

    def test_default_env_enemy_ids_cover_d1_to_d10_and_relic_dummy(self) -> None:
        client = SimClient("http://127.0.0.1:18080", self.catalog, {"is_set_mode": True, "is_auto_mode": False})
        env_ids = client.environment
        for eid in DIFFICULTY_ENVIRONMENT_ENEMY_IDS:
            self.assertIn(eid, env_ids)
        self.assertIn(RELIC_EFFECT_ENEMY_ID, env_ids)
        self.assertEqual(len(DIFFICULTY_ENVIRONMENT_ENEMY_IDS), 10)

    def test_enemy_hp_snapshots_parsing_and_backward_compat_fallback(self) -> None:
        client = SimClient("http://127.0.0.1:18080", self.catalog, self.profile)
        q = next(q for q in self.catalog.quests.values() if tw_col.infer_quest_difficulty(q) == 10 and q.bucket == "normal")
        q_dup = QuestEntry(
            quest_id=q.quest_id,
            wave_group_id=q.wave_group_id,
            quest_type=q.quest_type,
            area=q.area,
            limit_time=85,
            reward_id=1,
            enemy_ids=[51000101, 51000101],
            wave_total_hp=240000,
            canonical_wave_sig="dup_enemy_d10",
            bucket="normal",
        )
        cfg_dup = SimulationConfig(quest=q_dup, team_unit_ids=self.catalog.sorted_unit_ids()[:5], difficulty=10, runs=1)
        payload_dup = client.build_request(cfg_dup)
        excluded = client.environment
        excluded_uids = excluded | {
            self.catalog.enemies[eid].unit_id for eid in excluded if eid in self.catalog.enemies
        }

        # Case 1: PR #261 Validation.EnemyHpSnapshots with duplicate enemy IDs across slots + D10 env enemy
        raw_snapshots = {
            "Result": 2,
            "BattleFrames": 5100,
            "TotalDamage": 9999999,
            "CurrentSeed": 77,
            "Validation": {
                "EnemyHpSnapshots": [
                    {"Slot": 2, "EnemyId": 51000101, "InitialMaxHp": 200000, "FinalHp": 50000},
                    {"Slot": 0, "EnemyId": 51000101, "InitialMaxHp": 100000, "FinalHp": 100000},
                    {"Slot": 1, "EnemyId": 770901001, "InitialMaxHp": 99999999, "FinalHp": 99999999},
                ]
            },
        }
        parsed = client._parse(raw_snapshots, payload_dup, q_dup, self.catalog, excluded, excluded_uids)
        self.assertEqual(parsed.limit_time, 85)
        self.assertEqual(parsed.outcome_class, 1)  # timeout at 5100 frames for 85s
        self.assertAlmostEqual(parsed.damage_ratio, 0.5, places=6)
        self.assertEqual(parsed.enemy_final_hps, [100000, 50000])

        # Case 2: Backward-compatible fallback when Validation.EnemyHpSnapshots is absent
        cfg = SimulationConfig(quest=q, team_unit_ids=self.catalog.sorted_unit_ids()[:5], difficulty=10, runs=1)
        payload = client.build_request(cfg)
        raw_legacy = {
            "Result": 1,
            "BattleFrames": 2400,
            "TotalDamage": 125000,
            "CurrentSeed": 88,
            "EnemyList": [
                {"EnemyId": 51000101, "MaxHp": 120000, "CurrentHp": 60000},
                {"EnemyId": 51000102, "MaxHp": 130000, "CurrentHp": 65000},
                {"EnemyId": 770901001, "MaxHp": 99999999, "CurrentHp": 99999999},
            ],
        }
        parsed_legacy = client._parse(raw_legacy, payload, q, self.catalog, excluded, excluded_uids)
        self.assertEqual(parsed_legacy.outcome_class, 2)  # wipe
        self.assertAlmostEqual(parsed_legacy.damage_ratio, 0.5, places=6)
        self.assertEqual(parsed_legacy.enemy_final_hps, [60000, 65000])

    def test_sampler_non_5_difficulty_and_objective_high_rng(self) -> None:
        sampler = HighScoreSampler(self.catalog, self.profile, {"difficulty": 10, "seed": 123})
        self.assertEqual(sampler.difficulty, 10)
        summary = sampler.dry_run(12)
        self.assertEqual(summary["difficulty"], 10)
        self.assertEqual(summary["planned_battles"], 12)

        with self.assertRaises(ValueError):
            HighScoreSampler(self.catalog, self.profile, {"difficulty": 11})

        # Objective enemy unit_id & bucket checks
        self.assertTrue(is_high_rng_enemy_unit_id(310308))
        self.assertTrue(is_high_rng_enemy_unit_id(322702))
        self.assertTrue(is_high_rng_enemy_unit_id(261001))
        self.assertTrue(is_high_rng_enemy_unit_id(313705))
        self.assertFalse(is_high_rng_enemy_unit_id(200101))

        q_robot = next(q for q in self.catalog.quests.values() if q.bucket == "robot_ex")
        q_dual = next(q for q in self.catalog.quests.values() if q.bucket == "special_dual_ex")
        q_oex = next(q for q in self.catalog.quests.values() if q.bucket == "other_ex")
        q_norm = next(q for q in self.catalog.quests.values() if q.bucket == "normal")
        self.assertTrue(sampler._is_high_rng_quest(q_robot.quest_id))
        self.assertTrue(sampler._is_high_rng_quest(q_dual.quest_id))
        self.assertTrue(sampler._is_high_rng_quest(q_oex.quest_id))  # enemy unit_id 310308
        self.assertFalse(sampler._is_high_rng_quest(q_norm.quest_id))

        # Traditional Chinese keyword fallback when quest has no objective high-RNG enemy IDs
        q_trad = QuestEntry(
            quest_id=999999,
            wave_group_id=999999,
            quest_type=1,
            area=2,
            limit_time=90,
            reward_id=1,
            enemy_ids=[51000101],
            wave_total_hp=120000,
            canonical_wave_sig="trad_kw",
            bucket="normal",
            is_difficulty5_boss=False,
            quest_name="迷宮‧胡蜂女王",
        )
        self.catalog.quests[999999] = q_trad
        sampler2 = HighScoreSampler(self.catalog, self.profile, {"difficulty": 10, "seed": 123})
        self.assertTrue(sampler2._is_high_rng_quest(999999))

    def test_probe_simulator_tw_d7_d10_passes_and_catches_regressions(self) -> None:
        with _MockTwSimServer(self.catalog) as srv:
            client = SimClient(srv.url, self.catalog, self.profile)
            report = run_probe(client, bench_count=4, tw_d7_d10=True)
            self.assertTrue(report["passed"], json.dumps(report, ensure_ascii=False, indent=2))
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertTrue({
                "tw_d7_d10_env_gradient",
                "tw_d10_limit_time_85s",
                "tw_enhance_nodes_41_vs_81",
                "tw_high_risk_units_and_relics",
            }.issubset(by_name))
            # Verify outcome_class is emitted and D10 timeout truly hit outcome_class == 1
            self.assertEqual(by_name["tw_d10_limit_time_85s"]["details"]["outcome_class"], 1)
            self.assertLessEqual(by_name["tw_d10_limit_time_85s"]["details"]["battle_frames"], 5100)
            grad_details = by_name["tw_d7_d10_env_gradient"]["details"]
            self.assertGreaterEqual(grad_details["distinct_outcomes"], 2)
            for item in grad_details["by_difficulty"]:
                self.assertIn("outcome_class", item)

        with _MockTwSimServer(self.catalog, break_d10_timer=True) as srv_bad_timer:
            client = SimClient(srv_bad_timer.url, self.catalog, self.profile)
            report = run_probe(client, bench_count=4, tw_d7_d10=True)
            self.assertFalse(report["passed"])
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertFalse(by_name["tw_d10_limit_time_85s"]["passed"])

        # Anti-false-positive gate #1: early victory on D10 (never times out) must FAIL
        with _MockTwSimServer(self.catalog, force_d10_fast_win=True) as srv_fast_win:
            client = SimClient(srv_fast_win.url, self.catalog, self.profile)
            report = run_probe(client, bench_count=4, tw_d7_d10=True)
            self.assertFalse(report["passed"])
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertFalse(by_name["tw_d10_limit_time_85s"]["passed"])

        # Anti-false-positive gate #2: server ignoring LabyrinthDifficulty (4 identical D7-D10 results) must FAIL
        with _MockTwSimServer(self.catalog, ignore_difficulty=True) as srv_flat_diff:
            client = SimClient(srv_flat_diff.url, self.catalog, self.profile)
            report = run_probe(client, bench_count=4, tw_d7_d10=True)
            self.assertFalse(report["passed"])
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertFalse(by_name["tw_d7_d10_env_gradient"]["passed"])

        with _MockTwSimServer(self.catalog, break_enhance_delta=True) as srv_bad_enh:
            client = SimClient(srv_bad_enh.url, self.catalog, self.profile)
            report = run_probe(client, bench_count=4, tw_d7_d10=True)
            self.assertFalse(report["passed"])
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertFalse(by_name["tw_enhance_nodes_41_vs_81"]["passed"])


class TestTwPlanCollectAndMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = _make_tw_synthetic_catalog()
        self.profile_path = ROOT / "configs" / "sim_profile_tw_set.json"
        self.profile = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.profile_sha = sha256_file(self.profile_path)
        self.focus_units = [136501, 136901, 138901, 139801, 140501]

    def test_plan_double_key_isolation_and_tier1_tier2_determinism(self) -> None:
        with TemporaryDirectory() as td:
            tmp = Path(td)
            t1_dir = tmp / "tier1"
            t2_dir = tmp / "tier2"
            s1 = tw_col.build_plans(
                self.catalog,
                self.profile,
                profile_sha=self.profile_sha,
                out_dir=t1_dir,
                tier=1,
                seed=20270102,
                sealed_per_diff=4,
                sealed_teams=6,
                ab_per_diff=6,
                base_t1_per_diff=6,
                base_t1_teams=6,
                new_units_per_unit=4,
                new_units_teams=8,
                new_units_with_focus=5,
                focus_units=self.focus_units,
            )
            s2 = tw_col.build_plans(
                self.catalog,
                self.profile,
                profile_sha=self.profile_sha,
                out_dir=t2_dir,
                tier=2,
                seed=20270102,
                sealed_per_diff=4,
                sealed_teams=6,
                ab_per_diff=6,
                base_t1_per_diff=6,
                base_t1_teams=6,
                base_t2_extra_by_diff={7: 2, 8: 3, 9: 4, 10: 5},
                base_t2_teams=8,
                new_units_per_unit=4,
                new_units_teams=8,
                new_units_with_focus=5,
                focus_units=self.focus_units,
            )

            eval1 = json.loads((t1_dir / "tw_eval_plan.json").read_text(encoding="utf-8"))
            eval2 = json.loads((t2_dir / "tw_eval_plan.json").read_text(encoding="utf-8"))
            train1 = json.loads((t1_dir / "tw_train_plan.json").read_text(encoding="utf-8"))
            train2 = json.loads((t2_dir / "tw_train_plan.json").read_text(encoding="utf-8"))

            self.assertEqual(s1["eval_plan_sha256"], s2["eval_plan_sha256"])
            self.assertEqual(eval1, eval2)
            self.assertEqual(train1["stages"]["tw_base_t1"], train2["stages"]["tw_base_t1"])
            self.assertEqual(train1["stages"]["tw_new_units_t1"], train2["stages"]["tw_new_units_t1"])
            self.assertIn("tw_base_t2", train2["stages"])
            self.assertIn("tw_new_units_t2", train2["stages"])
            self.assertEqual(train2["stages"]["tw_base_t2"]["total_contexts"], 14)
            self.assertEqual(train2["stages"]["tw_new_units_t2"]["total_contexts"], 20)

            ab_scenarios = eval1["ab_bench"]["scenarios"]
            self.assertEqual(len(ab_scenarios), 24)
            normal_n = sum(1 for sc in ab_scenarios if sc["pool_regime"] == "normal")
            tight_n = sum(1 for sc in ab_scenarios if sc["pool_regime"] == "tight")
            self.assertEqual(normal_n, 12)
            self.assertEqual(tight_n, 12)
            for sc in ab_scenarios:
                self.assertEqual(sc["confirm_seeds"], list(range(60001, 60022)))
                self.assertEqual(sc["limit_time"], 85 if sc["difficulty"] == 10 else 90)

            bl_pids = set(eval1["blocklist"]["parent_state_ids"])
            bl_psks = set(eval1["blocklist"]["physical_state_keys"])
            self.assertGreater(len(bl_pids), 0)
            self.assertGreater(len(bl_psks), 0)
            for st_name, st_obj in train2["stages"].items():
                for c in st_obj["contexts"]:
                    self.assertNotIn(c["parent_state_id"], bl_pids, st_name)
                    self.assertNotIn(c["physical_state_key"], bl_psks, st_name)
                    self.assertEqual(c["limit_time"], 85 if c["difficulty"] == 10 else 90)

            bad_profile = dict(self.profile, is_auto_mode=True)
            with self.assertRaises(ValueError):
                tw_col.build_plans(
                    self.catalog, bad_profile, profile_sha=self.profile_sha, out_dir=tmp / "bad", tier=1
                )

    def test_run_resume_sharding_and_raw_merge_preservation(self) -> None:
        with TemporaryDirectory() as td, _MockTwSimServer(self.catalog) as srv:
            tmp = Path(td)
            plans_dir = tmp / "plans"
            tw_col.build_plans(
                self.catalog,
                self.profile,
                profile_sha=self.profile_sha,
                out_dir=plans_dir,
                tier=1,
                seed=20270102,
                sealed_per_diff=2,
                sealed_teams=4,
                ab_per_diff=4,
                base_t1_per_diff=2,
                base_t1_teams=5,
                new_units_per_unit=2,
                new_units_teams=8,
                new_units_with_focus=5,
                focus_units=self.focus_units,
            )
            eval_plan_path = plans_dir / "tw_eval_plan.json"
            train_plan_path = plans_dir / "tw_train_plan.json"

            sealed_raw_dir = tmp / "raw" / "tw_sealed"
            rec0_partial = tw_col.run_stage(
                plan_path=eval_plan_path,
                stage="tw_sealed",
                catalog=self.catalog,
                profile=self.profile,
                profile_sha=self.profile_sha,
                sim_url=srv.url,
                out_dir=sealed_raw_dir,
                workers=2,
                batch_size=8,
                worker_id=0,
                num_workers=2,
                shard_contexts=2,
                chunk_contexts=2,
                max_contexts=2,
                skip_warmup=True,
                strict_fail=True,
            )
            self.assertEqual(rec0_partial["status"], "partial_max_contexts")
            self.assertFalse(rec0_partial["complete"])
            self.assertEqual(rec0_partial["completed_contexts"], 2)
            self.assertTrue((sealed_raw_dir / "worker_0" / "receipt.json").is_file())

            with self.assertRaises(RuntimeError):
                tw_col.run_stage(
                    plan_path=eval_plan_path,
                    stage="tw_sealed",
                    catalog=self.catalog,
                    profile=self.profile,
                    profile_sha=self.profile_sha,
                    sim_url=srv.url,
                    out_dir=sealed_raw_dir,
                    workers=2,
                    batch_size=8,
                    worker_id=0,
                    num_workers=2,
                    skip_warmup=True,
                    resume=False,
                )

            rec0_done = tw_col.run_stage(
                plan_path=eval_plan_path,
                stage="tw_sealed",
                catalog=self.catalog,
                profile=self.profile,
                profile_sha=self.profile_sha,
                sim_url=srv.url,
                out_dir=sealed_raw_dir,
                workers=2,
                batch_size=8,
                worker_id=0,
                num_workers=2,
                shard_contexts=2,
                chunk_contexts=2,
                resume=True,
                skip_warmup=True,
                strict_fail=True,
            )
            self.assertTrue(rec0_done["complete"])
            self.assertEqual(rec0_done["status"], "completed")

            rec1_done = tw_col.run_stage(
                plan_path=eval_plan_path,
                stage="tw_sealed",
                catalog=self.catalog,
                profile=self.profile,
                profile_sha=self.profile_sha,
                sim_url=srv.url,
                out_dir=sealed_raw_dir,
                workers=2,
                batch_size=8,
                worker_id=1,
                num_workers=2,
                shard_contexts=2,
                chunk_contexts=2,
                skip_warmup=True,
                strict_fail=True,
            )
            self.assertTrue(rec1_done["complete"])

            base_raw_dir = tmp / "raw" / "tw_base_t1"
            for wid in (0, 1):
                r = tw_col.run_stage(
                    plan_path=train_plan_path,
                    stage="tw_base_t1",
                    catalog=self.catalog,
                    profile=self.profile,
                    profile_sha=self.profile_sha,
                    sim_url=srv.url,
                    out_dir=base_raw_dir,
                    workers=2,
                    batch_size=8,
                    worker_id=wid,
                    num_workers=2,
                    shard_contexts=2,
                    chunk_contexts=2,
                    skip_warmup=True,
                    strict_fail=True,
                )
                self.assertTrue(r["complete"])

            nu_raw_dir = tmp / "raw" / "tw_new_units_t1"
            r_nu = tw_col.run_stage(
                plan_path=train_plan_path,
                stage="tw_new_units_t1",
                catalog=self.catalog,
                profile=self.profile,
                profile_sha=self.profile_sha,
                sim_url=srv.url,
                out_dir=nu_raw_dir,
                workers=2,
                batch_size=16,
                worker_id=0,
                num_workers=1,
                shard_contexts=5,
                chunk_contexts=5,
                skip_warmup=True,
                strict_fail=True,
            )
            self.assertTrue(r_nu["complete"])

            self.assertGreater(len(srv.seen_payloads), 0)
            saw_d10_85 = False
            for p in srv.seen_payloads:
                self.assertIs(p["IsAutoMode"], False)
                self.assertIs(p["IsSetMode"], True)
                self.assertIs(p["IsSemanMode"], False)
                if int(p["LabyrinthDifficulty"]) == 10:
                    self.assertEqual(int(p["BattleTime"]), 85)
                    saw_d10_85 = True
                else:
                    self.assertEqual(int(p["BattleTime"]), 90)
            self.assertTrue(saw_d10_85)

            merged_dir = tmp / "merged"
            m_sealed = tw_merge.merge_stage_shards(
                plan_path=eval_plan_path,
                stage="tw_sealed",
                worker_dirs=[sealed_raw_dir],
                out_dir=merged_dir,
                eval_plan_path=eval_plan_path,
                shard_rows=10,
            )
            self.assertEqual(m_sealed["completed_contexts"], 8)
            self.assertEqual(m_sealed["total_rows"], 32)

            m_base = tw_merge.merge_stage_shards(
                plan_path=train_plan_path,
                stage="tw_base_t1",
                worker_dirs=[base_raw_dir / "worker_1", base_raw_dir / "worker_0"],
                out_dir=merged_dir,
                eval_plan_path=eval_plan_path,
                other_manifests=[merged_dir / "tw_sealed.manifest.json"],
                shard_rows=15,
            )
            self.assertEqual(m_base["completed_contexts"], 8)
            self.assertEqual(m_base["total_rows"], 40)

            m_nu = tw_merge.merge_stage_shards(
                plan_path=train_plan_path,
                stage="tw_new_units_t1",
                worker_dirs=[nu_raw_dir],
                out_dir=merged_dir,
                eval_plan_path=eval_plan_path,
                other_manifests=[merged_dir / "tw_sealed.manifest.json"],
            )
            self.assertEqual(m_nu["completed_contexts"], 10)
            self.assertEqual(m_nu["total_rows"], 80)

            sealed_rows = self._read_merged_rows(merged_dir, "tw_sealed.manifest.json")
            self.assertEqual(
                [(r["stage"], r["plan_index"], r["team_index"]) for r in sealed_rows],
                sorted((r["stage"], r["plan_index"], r["team_index"]) for r in sealed_rows),
            )
            for r in sealed_rows:
                self.assertEqual(r["split"], "sealed")
                self.assertEqual(r["sim_mode"], "set")
                self.assertEqual(r["db_version"], "tw_620030")
                self.assertIn(r["difficulty"], (7, 8, 9, 10))
                self.assertEqual(r["limit_time"], 85 if r["difficulty"] == 10 else 90)
                self.assertTrue(r["parent_state_id"].startswith("ps_"))
                self.assertTrue(r["physical_state_key"].startswith("psk_"))

            base_rows = self._read_merged_rows(merged_dir, "tw_base_t1.manifest.json")
            self.assertEqual(
                [(r["stage"], r["plan_index"], r["team_index"]) for r in base_rows],
                sorted((r["stage"], r["plan_index"], r["team_index"]) for r in base_rows),
            )
            confirmed_rows = [r for r in base_rows if r["confirmed_n_runs"] == 6]
            self.assertEqual(len(confirmed_rows), 8 * 3)
            for r in base_rows:
                self.assertEqual(r["split"], "")
                self.assertEqual(r["sim_mode"], "set")
                self.assertIsNotNone(r["policy_state_value_win"])
                self.assertIn("confirmed_outcome_counts", r)
                self.assertIn("policy_state_value_rem_time", r)

            nu_rows = self._read_merged_rows(merged_dir, "tw_new_units_t1.manifest.json")
            by_ctx: dict[int, list[dict[str, Any]]] = {}
            for r in nu_rows:
                by_ctx.setdefault(int(r["plan_index"]), []).append(r)
            for grp in by_ctx.values():
                self.assertEqual(sum(1 for r in grp if r["includes_focus_unit"]), 5)
                self.assertEqual(sum(1 for r in grp if not r["includes_focus_unit"]), 3)

            lock = json.loads((merged_dir / "tw_dataset_lock.json").read_text(encoding="utf-8"))
            self.assertEqual(set(lock["stages"].keys()), {"tw_sealed", "tw_base_t1", "tw_new_units_t1"})
            self.assertEqual(lock["sim_mode"], "set")
            self.assertEqual(lock["db_version"], "tw_620030")

    def test_merge_rejects_missing_worker_tamper_and_double_key_leakage(self) -> None:
        with TemporaryDirectory() as td, _MockTwSimServer(self.catalog) as srv:
            tmp = Path(td)
            plans_dir = tmp / "plans"
            tw_col.build_plans(
                self.catalog,
                self.profile,
                profile_sha=self.profile_sha,
                out_dir=plans_dir,
                tier=1,
                seed=20270102,
                sealed_per_diff=1,
                sealed_teams=4,
                ab_per_diff=2,
                base_t1_per_diff=1,
                base_t1_teams=4,
                new_units_per_unit=1,
                new_units_teams=8,
                new_units_with_focus=5,
                focus_units=self.focus_units[:2],
            )
            eval_plan_path = plans_dir / "tw_eval_plan.json"
            train_plan_path = plans_dir / "tw_train_plan.json"
            base_raw_dir = tmp / "raw" / "tw_base_t1"
            for wid in (0, 1):
                tw_col.run_stage(
                    plan_path=train_plan_path,
                    stage="tw_base_t1",
                    catalog=self.catalog,
                    profile=self.profile,
                    profile_sha=self.profile_sha,
                    sim_url=srv.url,
                    out_dir=base_raw_dir,
                    workers=2,
                    batch_size=8,
                    worker_id=wid,
                    num_workers=2,
                    skip_warmup=True,
                )

            with self.assertRaises(ValueError):
                tw_merge.merge_stage_shards(
                    plan_path=train_plan_path,
                    stage="tw_base_t1",
                    worker_dirs=[base_raw_dir / "worker_0"],
                    out_dir=tmp / "m_missing",
                )

            train_plan = json.loads(train_plan_path.read_text(encoding="utf-8"))
            leaked_psk = train_plan["stages"]["tw_base_t1"]["contexts"][0]["physical_state_key"]
            evil_eval = json.loads(eval_plan_path.read_text(encoding="utf-8"))
            evil_eval["blocklist"]["physical_state_keys"].append(leaked_psk)
            evil_eval_path = tmp / "evil_eval_plan.json"
            evil_eval_path.write_text(json.dumps(evil_eval), encoding="utf-8")
            evil_train = dict(train_plan, eval_plan_sha256=sha256_file(evil_eval_path))
            evil_train_path = tmp / "evil_train_plan.json"
            evil_train_path.write_text(json.dumps(evil_train), encoding="utf-8")
            new_train_sha = sha256_file(evil_train_path)
            for wid in (0, 1):
                mp = base_raw_dir / f"worker_{wid}" / f"worker_{wid}.manifest.json"
                wm = json.loads(mp.read_text(encoding="utf-8"))
                wm["plan_sha256"] = new_train_sha
                mp.write_text(json.dumps(wm), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Eval blocklist leakage"):
                tw_merge.merge_stage_shards(
                    plan_path=evil_train_path,
                    stage="tw_base_t1",
                    worker_dirs=[base_raw_dir],
                    out_dir=tmp / "m_leak",
                    eval_plan_path=evil_eval_path,
                )

            shard_fp = next((base_raw_dir / "worker_0").glob("*.jsonl.gz"))
            shard_fp.write_bytes(shard_fp.read_bytes() + b"tamper")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tw_merge.merge_stage_shards(
                    plan_path=evil_train_path,
                    stage="tw_base_t1",
                    worker_dirs=[base_raw_dir],
                    out_dir=tmp / "m_tamper",
                )

    def test_failed_context_complete_false_nonzero_exit_and_retry_failed(self) -> None:
        with TemporaryDirectory() as td:
            tmp = Path(td)
            cat_path = tmp / "catalog.json"
            self.catalog.save(cat_path)
            plans_dir = tmp / "plans"
            tw_col.build_plans(
                self.catalog,
                self.profile,
                profile_sha=self.profile_sha,
                out_dir=plans_dir,
                tier=1,
                seed=20270102,
                sealed_per_diff=1,
                sealed_teams=4,
                ab_per_diff=2,
                base_t1_per_diff=1,
                base_t1_teams=4,
                new_units_per_unit=1,
                new_units_teams=8,
                new_units_with_focus=5,
                focus_units=self.focus_units[:2],
            )
            eval_plan_path = plans_dir / "tw_eval_plan.json"
            eval_plan = json.loads(eval_plan_path.read_text(encoding="utf-8"))
            fail_qid = int(eval_plan["sealed"]["contexts"][0]["quest_id"])
            raw_dir = tmp / "raw" / "tw_sealed"

            with _MockTwSimServer(self.catalog, fail_quest_ids={fail_qid}) as srv:
                base_argv = [
                    "run",
                    "--plan", str(eval_plan_path),
                    "--stage", "tw_sealed",
                    "--catalog", str(cat_path),
                    "--profile", str(self.profile_path),
                    "--sim-url", srv.url,
                    "--out-dir", str(raw_dir),
                    "--workers", "2",
                    "--batch-size", "8",
                    "--skip-warmup",
                ]
                # 1) Initial run hits injected failure -> must exit 1 and mark complete=False
                rc1 = tw_col.main(base_argv)
                self.assertEqual(rc1, 1)
                rec1 = json.loads((raw_dir / "worker_0" / "receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(rec1["complete"])
                self.assertGreater(rec1["failed_contexts"], 0)
                self.assertEqual(rec1["status"], "failed_contexts_remaining")

                # 2) Re-running --resume WITHOUT --retry-failed must still keep complete=False and exit 1
                rc2 = tw_col.main([*base_argv, "--resume"])
                self.assertEqual(rc2, 1)
                rec2 = json.loads((raw_dir / "worker_0" / "receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(rec2["complete"])
                self.assertEqual(rec2["failed_contexts"], rec1["failed_contexts"])

                # 3) Resolve failure and re-run with --resume --retry-failed -> retries failed indices and completes!
                srv.fail_quest_ids.clear()
                rc3 = tw_col.main([*base_argv, "--resume", "--retry-failed"])
                self.assertEqual(rc3, 0)
                rec3 = json.loads((raw_dir / "worker_0" / "receipt.json").read_text(encoding="utf-8"))
                self.assertTrue(rec3["complete"])
                self.assertEqual(rec3["failed_contexts"], 0)
                self.assertEqual(rec3["status"], "completed")

            merged = tw_merge.merge_stage_shards(
                plan_path=eval_plan_path,
                stage="tw_sealed",
                worker_dirs=[raw_dir],
                out_dir=tmp / "merged",
                eval_plan_path=eval_plan_path,
            )
            self.assertEqual(merged["completed_contexts"], 4)

    def test_warmup_propagates_simulation_timeout_immediately(self) -> None:
        pool = tw_col.TwFastSimPool("http://127.0.0.1:18080", self.catalog, self.profile, workers=2)
        calls = 0

        def fake_sim(_batch: Any) -> Any:
            nonlocal calls
            calls += 1
            raise SimulationTimeoutError("simulated timeout")

        pool.client.simulate_batch_single_runs = fake_sim  # type: ignore[method-assign]
        with self.assertRaises(SimulationTimeoutError):
            pool.warmup_all()
        self.assertEqual(calls, 1)

    @staticmethod
    def _read_merged_rows(merged_dir: Path, manifest_name: str) -> list[dict[str, Any]]:
        m = json.loads((merged_dir / manifest_name).read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        for sname in sorted(m["shards"].keys()):
            with gzip.open(merged_dir / sname, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows


class TestVerifyTwJpDbAndStaticConfigs(unittest.TestCase):
    @staticmethod
    def _create_mini_db(path: Path, *, unit_ids: list[int], max_rank: int, max_cr: int, is_tw: bool) -> None:
        conn = sqlite3.connect(str(path))
        try:
            conn.execute("CREATE TABLE unit_data (unit_id INTEGER PRIMARY KEY)")
            conn.executemany("INSERT INTO unit_data VALUES (?)", [(u,) for u in unit_ids])
            if is_tw:
                conn.execute("CREATE TABLE labyrinth_npc_unit_data (unit_id INTEGER PRIMARY KEY)")
                conn.executemany("INSERT INTO labyrinth_npc_unit_data VALUES (?)", [(u,) for u in unit_ids])
            conn.execute("CREATE TABLE unit_promotion (promotion_level INTEGER)")
            conn.execute("INSERT INTO unit_promotion VALUES (?)", (max_rank,))
            conn.execute("CREATE TABLE connect_rank_chart (rank INTEGER)")
            if max_cr > 0:
                conn.execute("INSERT INTO connect_rank_chart VALUES (?)", (max_cr,))
            conn.execute("CREATE TABLE experience_team (team_level INTEGER)")
            conn.execute("INSERT INTO experience_team VALUES (350)")
            conn.execute("CREATE TABLE labyrinth_enhance_node (node_id INTEGER PRIMARY KEY)")
            conn.executemany("INSERT INTO labyrinth_enhance_node VALUES (?)", [(i,) for i in range(1, 82)])
            conn.commit()
        finally:
            conn.close()

    def test_verify_tw_jp_db_pass_and_fail_gates(self) -> None:
        with TemporaryDirectory() as td:
            tmp = Path(td)
            tw_db = tmp / "tw.db"
            jp_ok = tmp / "jp_ok.db"
            jp_missing = tmp / "jp_missing.db"
            jp_low_rank = tmp / "jp_low_rank.db"

            self._create_mini_db(tw_db, unit_ids=[100101, 138901, 140501], max_rank=42, max_cr=15, is_tw=True)
            self._create_mini_db(jp_ok, unit_ids=[100101, 138901, 140501, 149901], max_rank=43, max_cr=15, is_tw=False)
            self._create_mini_db(jp_missing, unit_ids=[100101, 138901], max_rank=43, max_cr=15, is_tw=False)
            self._create_mini_db(jp_low_rank, unit_ids=[100101, 138901, 140501], max_rank=39, max_cr=0, is_tw=False)

            rep_ok = verify_tw_jp_db.verify_tw_jp_dbs(jp_ok, tw_db)
            self.assertTrue(rep_ok["passed"])
            self.assertEqual(verify_tw_jp_db.main(["--jp-db", str(jp_ok), "--tw-db", str(tw_db)]), 0)

            rep_miss = verify_tw_jp_db.verify_tw_jp_dbs(jp_missing, tw_db)
            self.assertFalse(rep_miss["passed"])
            self.assertEqual(rep_miss["missing_tw_npc_units"], [140501])
            self.assertEqual(verify_tw_jp_db.main(["--jp-db", str(jp_missing), "--tw-db", str(tw_db)]), 1)

            rep_low = verify_tw_jp_db.verify_tw_jp_dbs(jp_low_rank, tw_db)
            self.assertFalse(rep_low["passed"])
            self.assertFalse(rep_low["checks"]["jp_max_rank_sufficient"])
            self.assertFalse(rep_low["checks"]["jp_connect_rank_sufficient"])

    def test_tw_profile_and_patch_sanity(self) -> None:
        profile = json.loads((ROOT / "configs" / "sim_profile_tw_set.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["db_version"], "tw_620030")
        self.assertEqual(profile["sim_db_version"], 620030)
        self.assertEqual(profile["difficulties"], [7, 8, 9, 10])
        self.assertIs(profile["is_auto_mode"], False)
        self.assertIs(profile["is_set_mode"], True)
        self.assertIs(profile["is_seman_mode"], False)
        self.assertEqual(profile["pcr_version_data"]["CharacterVersionJP"], 10070600)
        self.assertEqual(profile["pcr_version_data"]["BossVersionJP"], 10070600)
        self.assertEqual(profile["pcr_version_data"]["BossVersionCN"], 620030)
        self.assertIs(profile["pcr_version_data"]["useJP"], False)
        self.assertEqual(
            set(profile["exclude_environment_enemy_ids"]),
            set(DIFFICULTY_ENVIRONMENT_ENEMY_IDS) | {RELIC_EFFECT_ENEMY_ID},
        )
        self.assertEqual(len(profile["offline_cache"]["new_tw_unit_ids"]), 23)

        patch_text = (ROOT / "patches" / "pcrcalculator_tw_master.patch").read_text(encoding="utf-8")
        self.assertIn("Assets/Scrips/PCRCalcularor/MainManager.cs", patch_text)
        self.assertIn("masterRef.ConnectRankStatusDic.Count > 0 ? masterRef : dbTool", patch_text)
        self.assertIn("LabyrinthQuestDataDic.OverrideWith", patch_text)
        self.assertIn("LabyrinthEnhanceNodeDic.OverrideWith", patch_text)
        self.assertIn("LabyrinthSkillActionReplaceDic", patch_text)


if __name__ == "__main__":
    unittest.main()
