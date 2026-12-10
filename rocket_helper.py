# -*- coding: utf-8 -*-

"""
YCS1003 학생용 SDK — rocket-env 판 (2026-2~)

`highway_helper.py` 를 대체한다. 서버 API(인증·학습로그·라운드·제출)는 그대로
쓰고, 환경 의존 부분만 rocket-env 로 바꿨다. 두 파일을 공통 베이스로 합치지
않은 것은 의도적이다 — highway_helper 는 2026-1 학기가 끝날 때까지 살아 있어야
하고, 살아 있는 과목의 모듈에 새 과목을 끼워 넣으면 둘 다 위험해진다.

## highway 판과 달라진 점

1. **알고리즘이 둘이다.** DQN 과 PPO 를 모두 받는다. 2026-09-05 전수 스윕
   (6프리셋 × 5시드 × 1M) 에서 PPO+관측정규화는 basic 92% / attitude 82% /
   descent 53% / wind 22% 였다. DQN 은 **최종 모델 기준 0~6%** 지만 학습 도중
   최고 체크포인트로는 basic 63%(3시드 76/74/40) 다 — 중반에 정점을 찍고
   무너지기 때문이다. 그래서 `_best` 체크포인트 저장이 필수다(아래 3번).

2. **관측 정규화 통계를 제출물에 싣는다.** PPO 에서 관측 정규화를 빼면
   basic 라운드가 92% → 3% 로 무너진다. 통계가 빠진 채 채점되면 **에러 없이
   점수만 낮게** 나와 학생이 원인을 알 수 없다. 그래서 `VecNormalize` 를 쓰면
   체크포인트 옆에 `_obs_rms.npz` 를 같이 저장하고 제출 zip 에도 넣는다.
   (서버 쪽 대응: backend/courses/ycs1003/evaluation.py)

3. **체크포인트마다 평가해 `_best` 를 남긴다.** DQN 은 학습을 오래 할수록
   좋아지지 않는다(위 참고). 최종 모델만 제출하면 학습에 성공하고도 0% 를
   받는다. 이 저장 정책은 편의 기능이 아니라 채점의 전제조건이다.

4. **설정 검증이 observation 규격 대신 `validate_train_config` 다.** rocket-env
   는 관측이 11차원으로 고정이라 규격 불일치가 애초에 없다. 대신 학생이 학습용
   으로 바꾼 보상·성공조건이 평가 설정과 다른 것을 경고한다 — 그 어긋남 자체가
   이 과제의 교보재라 막지 않고 알려만 준다(task 불일치만 오류).

## 제출 zip 포맷 (서버와의 계약)

    model_config.json   {algo, net_arch, activation_fn, obs_norm, preset, round_id, env_hash}
    policy_weights.pth  policy.state_dict()
    obs_rms.npz         (obs_norm=true 일 때만) mean/var/clip_obs/epsilon
"""

import glob
import io
import json
import os
import re
import sys
import time
import zipfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests

# Colab 에는 옛 `gym` 패키지가 깔려 있다. SB3 는 체크포인트를 저장할 때마다 버전 정보를 남기려고
# `import gym` 을 시도하는데(get_system_info), 그 순간 "Gym has been unmaintained since 2022 …"
# 안내가 출력된다. 이 프로젝트는 gymnasium 만 쓰므로 옛 gym 을 import 할 수 없게 막는다
# (SB3 는 ImportError 를 잡고 넘어간다). 이미 불러온 상태라면 건드리지 않는다.
if "gym" not in sys.modules:
    sys.modules["gym"] = None

# ============================================================
# 서버 설정
# ============================================================

DEFAULT_SUBMIT_SERVER_URL = "https://yggle.org"

HELPER_VERSION = "2026-11-17.v1"

global_auth_user: Dict[str, Any] = {}


def get_server_url() -> str:
    return os.environ.get("SUBMIT_SERVER_URL", "").strip() or DEFAULT_SUBMIT_SERVER_URL


SUBMIT_SERVER_URL = get_server_url()

try:
    from zoneinfo import ZoneInfo

    KST = ZoneInfo("Asia/Seoul")
except Exception:  # pragma: no cover
    KST = None

try:
    import google.colab  # noqa: F401

    _IS_COLAB = True
except ImportError:
    _IS_COLAB = False


def _now_str() -> str:
    now = datetime.now(KST) if KST else datetime.now()
    return now.replace(microsecond=0).isoformat()


def _get_auth_headers() -> Dict[str, str]:
    token = global_auth_user.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _require_auth() -> bool:
    if not global_auth_user.get("student_id"):
        print("인증 정보가 없습니다. authenticate() 를 먼저 실행하세요.")
        return False
    return True


# ============================================================
# 1. 인증 / 상태
# ============================================================


def _api_key_login(s_id: str = "", s_name: str = "", s_email: str = "",
                   api_key: str = "") -> Dict[str, Any]:
    """예전 API Key 로그인 — 발급 정보가 없는 노트북 호환용."""
    result: Dict[str, Any] = {"status": "error", "message": "", "user": None}

    for value, label in ((s_id, "학번"), (s_name, "이름"),
                         (s_email, "EMAIL"), (api_key, "API Key")):
        if not value:
            result["message"] = f"❌ {label}을(를) 입력해주세요."
            print(result["message"])
            return result

    try:
        r = requests.post(f"{SUBMIT_SERVER_URL}/api/auth/colab-login",
                          json={"student_id": s_id, "api_key": api_key, "course_id": "ycs1003"}, timeout=10)
    except Exception as e:
        result["message"] = f"인증 중 예외 발생: {e}"
        print(f"❌ {result['message']}")
        return result

    if r.status_code != 200:
        try:
            err = r.json().get("detail", r.text)
        except Exception:
            err = r.text
        result["message"] = f"서버 응답 오류 ({r.status_code}): {err}"
        print(f"❌ {result['message']}")
        return result

    response = r.json()
    if response.get("result") != "success":
        result["message"] = response.get("message", "수강생 인증 실패!")
        print(f"❌ {result['message']}")
        return result

    global_auth_user.update({
        "semester": response.get("semester"),
        "class_id": response.get("class_id"),
        "student_id": response.get("user_id"),
        "student_name": response.get("user_name"),
        "email": response.get("email"),
        "api_key": api_key,
        "access_token": response.get("access_token"),
    })
    msg = (f"수강생 인증 성공! ({global_auth_user['semester']} "
           f"{global_auth_user['class_id']} {global_auth_user['student_id']} "
           f"{global_auth_user['student_name']})")
    print(f"✅ {msg}")
    print(f"   helper 버전: {HELPER_VERSION}")
    result.update({"status": "success", "message": msg, "user": global_auth_user})
    return result


def _notebook_info():
    """노트북 첫 셀(노트북 발급 정보)이 정의한 YGGLE_NOTEBOOK. 없으면 None."""
    import __main__
    info = getattr(__main__, "YGGLE_NOTEBOOK", None)
    return info if isinstance(info, dict) else None


def _in_notebook():
    """Colab·Jupyter 처럼 HTML 을 그릴 수 있는 노트북 커널인가."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and hasattr(ip, "kernel")
    except Exception:
        return False


def _show_login_link(url, code):
    if _in_notebook():
        from IPython.display import HTML, display
        display(HTML(
            '<div style="border:2px solid #7a2a34;border-radius:12px;padding:14px 18px;margin:8px 0;'
            'font-size:15px;line-height:1.7">'
            '<b>yggle.org 로그인 승인이 필요합니다</b><br>'
            f'1. <a href="{url}" target="_blank" style="font-weight:700">여기를 눌러 yggle.org에서 승인</a>'
            ' (Google 로그인 상태여야 합니다)<br>'
            f'2. 화면의 코드가 <b style="font-family:monospace;font-size:18px">{code}</b> 인지 확인하고 <b>승인</b><br>'
            '3. 이 셀로 돌아오면 자동으로 완료됩니다 (10분 안에)</div>'))
        return
    # 터미널 등 HTML 을 못 그리는 곳에서만 글로 안내하고 브라우저를 연다.
    print(f"브라우저에서 아래 주소를 열어 코드 {code} 를 확인하고 승인하세요 (10분 안에).\n{url}")
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:
        pass


def authenticate(s_id="", s_name="", s_email="", api_key=""):
    """yggle.org 브라우저 승인으로 로그인한다.

    노트북에 비밀값을 두지 않는다 — 셀에 나온 링크를 눌러 yggle.org(Google 로그인)에서
    승인하면 이 런타임에만 토큰이 생긴다. 프로젝트 노트북(첫 셀에 발급 정보가 있는 노트북)은
    이 방식만 쓴다. 발급 정보가 없는 예전·실습 노트북에서 api_key 를 주면 예전 방식으로 로그인한다.
    """
    result = {"status": "error", "message": "", "user": None}
    nb = _notebook_info()
    if nb is None and api_key:
        return _api_key_login(s_id, s_name, s_email, api_key)
    if nb is None:
        print("노트북 발급 정보(맨 위 셀)가 없습니다. yggle.org 대회 페이지에서 받은 노트북이면 맨 위 셀부터 실행하세요.")

    try:
        r = requests.post(f"{SUBMIT_SERVER_URL}/api/auth/device/start",
                          json={"notebook": nb, "client": f"rocket_helper {HELPER_VERSION}"}, timeout=10)
        r.raise_for_status()
        start = r.json()
    except Exception as e:
        result["message"] = f"로그인 요청을 만들지 못했습니다: {e}"
        print(result["message"])
        return result

    _show_login_link(start["verification_uri_complete"], start["user_code"])
    deadline = time.time() + int(start.get("expires_in", 600))
    interval = max(2, int(start.get("interval", 3)))
    errors = 0
    try:
        while time.time() < deadline:
            time.sleep(interval)
            try:
                resp = requests.post(f"{SUBMIT_SERVER_URL}/api/auth/device/token",
                                     json={"device_code": start["device_code"]}, timeout=10)
                data = resp.json()
                errors = 0
            except Exception:
                errors += 1
                if errors >= 10:
                    break
                continue
            status = data.get("status")
            if status == "pending":
                continue
            if status == "approved":
                global_auth_user.clear()
                global_auth_user.update({
                    "semester": data.get("semester"),
                    "class_id": data.get("class_id"),
                    "student_id": data.get("user_id"),
                    "student_name": data.get("user_name"),
                    "email": data.get("email"),
                    "access_token": data.get("access_token"),
                    "notebook_id": (nb or {}).get("notebook_id"),
                })
                msg = (f"수강생 인증 성공! ({global_auth_user['semester']} {global_auth_user['class_id']} "
                       f"{global_auth_user['student_id']} {global_auth_user['student_name']})")
                print(msg)
                if data.get("mismatch"):
                    print(f"주의: 이 노트북은 다른 학생({data.get('notebook_student_id')})에게 발급된 노트북입니다. "
                          "이 접속은 기록되었습니다. 본인 노트북을 yggle.org 에서 받아 쓰세요.")
                result.update({"status": "success", "message": msg, "user": global_auth_user})
                return result
            if status == "denied":
                result["message"] = "yggle.org 에서 로그인을 거부했습니다."
                print(result["message"])
                return result
            break
    except KeyboardInterrupt:
        result["message"] = "로그인을 취소했습니다."
        print(result["message"])
        return result
    result["message"] = "승인 시간이 지났습니다. 이 셀을 다시 실행하세요."
    print(result["message"])
    return result


def ping() -> Dict[str, Any]:
    """서버 상태 확인."""
    try:
        r = requests.get(f"{SUBMIT_SERVER_URL}/health", timeout=10)
        try:
            response = r.json()
        except ValueError:
            return {"status": "error", "message": "서버 응답 형식이 올바르지 않습니다."}
        response.setdefault("status", "success" if r.status_code == 200 else "error")
        return response
    except requests.exceptions.Timeout:
        return {"status": "error", "message": "서버 응답 시간 초과 (Timeout)."}
    except requests.exceptions.ConnectionError:
        return {"status": "error", "message": "서버 연결 실패."}
    except Exception as e:
        return {"status": "error", "message": f"시스템 에러: {e}"}


# ============================================================
# 2. 학습 로그
# ============================================================


def submit_log(message: str, log_type: str = "train_event") -> None:
    """텍스트를 서버 학습 로그로 전송. 훈련 시작/종료 시 자동 호출된다."""
    message = (message or "").strip()
    if not message or not global_auth_user.get("student_id"):
        return
    try:
        r = requests.post(
            f"{SUBMIT_SERVER_URL}/api/ycs1003/learning_log/add",
            json={"student_id": global_auth_user["student_id"], "content": message,
                  "log_type": log_type, "client_ts": time.time()},
            headers=_get_auth_headers(), timeout=10)
        print(f"[Auto-Log] 서버에 기록되었습니다. (길이: {len(message)})"
              if r.status_code == 200 else f"[Auto-Log] 전송 실패: {r.status_code}")
    except Exception as e:
        print(f"[Auto-Log] 오류: {e}")


def learning_log(limit: int = 20) -> None:
    """최근 학습 로그를 출력한다. 작성은 웹(yggle.org/logs/ycs1003)에서 한다."""
    if not _require_auth():
        return
    try:
        r = requests.get(
            f"{SUBMIT_SERVER_URL}/api/ycs1003/learning_log/{global_auth_user['student_id']}",
            params={"limit": limit}, headers=_get_auth_headers(), timeout=15)
        r.raise_for_status()
        logs = r.json()
    except Exception as e:
        print(f"학습 로그 조회 실패: {e}")
        return

    items = logs.get("logs", logs) if isinstance(logs, dict) else logs
    if not items:
        print("아직 작성한 학습 로그가 없습니다.")
    else:
        print(f"최근 학습 로그 {len(items)}건")
        for it in items:
            when = it.get("created_at") or it.get("client_ts") or ""
            content = (it.get("content") or "").replace("\n", " ")[:100]
            print(f"  [{str(when)[:16]}] {content}")
    print(f"\n작성: {SUBMIT_SERVER_URL}/logs/ycs1003")


# ============================================================
# 3. 라운드 조회
# ============================================================


def _fmt_kst(ts: Optional[float]) -> str:
    """epoch → '12/11 20:00' (KST). Colab 런타임은 UTC 라 시간대를 직접 붙인다."""
    from datetime import timedelta, timezone
    if not ts:
        return "?"
    return datetime.fromtimestamp(ts, timezone(timedelta(hours=9))).strftime("%m/%d %H:%M")


def _round_state(x: Dict[str, Any]) -> str:
    """지금 제출할 수 있는지 — 관리자 status(open/closed)가 아니라 제출 창 시각으로 판단한다."""
    if x.get("status") != "open":
        return "닫힘"
    start = x.get("submit_from") or x.get("start")
    end = x.get("submit_to") or x.get("end")
    now = time.time()
    if start and now < start:
        return f"{_fmt_kst(start)} 열림 예정"
    if end and now > end:
        return "마감"
    return f"제출 가능(~{_fmt_kst(end)})" if end else "제출 가능"


def get_available_rounds(round_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """제출 가능한 라운드 목록. round_types 로 걸러낼 수 있다."""
    try:
        r = requests.get(f"{SUBMIT_SERVER_URL}/api/ycs1003/rounds",
                         headers=_get_auth_headers(), timeout=10)
        r.raise_for_status()
        rounds = r.json()
    except Exception as e:
        print(f"라운드 조회 실패: {e}")
        return []

    if isinstance(rounds, dict):
        rounds = rounds.get("rounds", [])
    if round_types:
        rounds = [x for x in rounds if x.get("round_type") in round_types]

    print(f"라운드 {len(rounds)}개")
    for x in rounds:
        env = x.get("env_config") or {}
        init = env.get("init") or {}
        print(f"  {x.get('round_id'):<14} {x.get('round_type'):<12} "
              f"{_round_state(x):<18} 고도 {init.get('y', '?')}m "
              f"바람 {(env.get('wind') or {}).get('mode', '?')} "
              f"평가 {x.get('n_episodes')}판")
    return rounds


def get_round(round_id: str) -> Optional[Dict[str, Any]]:
    """라운드 하나의 전체 정의(env_config 포함)."""
    for x in get_available_rounds():
        if x.get("round_id") == round_id:
            return x
    print(f"라운드 '{round_id}' 를 찾을 수 없습니다 (마감되었거나 아직 안 열림).")
    return None


def get_leaderboard(round_id: Optional[str] = None) -> Dict[str, Any]:
    path = f"/api/ycs1003/leaderboard/{round_id}" if round_id else "/api/ycs1003/leaderboard"
    try:
        r = requests.get(f"{SUBMIT_SERVER_URL}{path}", headers=_get_auth_headers(), timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# 4. 학습 설정 → 환경
# ============================================================


def _resolve_env_config(config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(학습용 env_config, 평가용 env_config) 를 만든다.

    `round_id` 가 있으면 **서버가 정한 평가 설정**을 받아 그것을 기준으로 삼는다.
    학습용은 거기에 `train_env_overrides` 를 얹은 것이다. 이렇게 해야 "내가
    최적화하는 것"과 "내가 평가받는 것"의 차이가 코드에 드러난다.
    """
    from rocket_env.config import PRESETS, build_config

    round_id = config.get("round_id")
    if round_id:
        info = get_round(round_id)
        if info is None:
            raise ValueError(f"라운드 '{round_id}' 조회 실패")
        eval_cfg = build_config(info["env_config"])
    else:
        preset = config.get("preset", "landing-basic")
        if preset not in PRESETS:
            raise ValueError(f"알 수 없는 preset: {preset!r}. 가능: {list(PRESETS)}")
        eval_cfg = build_config(PRESETS[preset])

    overrides = config.get("train_env_overrides") or {}
    # 깊은 병합 — {"reward": {"soft_v_ref": 3}} 처럼 일부만 바꿔도 라운드의 나머지 보상
    # 설정(success_soft 등)은 유지된다. 얕은 병합이면 reward 통째로 기본값으로 돌아갔다.
    train_cfg = build_config(_deep_merge(_strip_runtime_keys(eval_cfg), overrides)) \
        if overrides else json_roundtrip(eval_cfg)

    if config.get("livery"):
        train_cfg["livery"] = config["livery"]
    return train_cfg, eval_cfg


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    out = json_roundtrip(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = json_roundtrip(value)
    return out


def _strip_runtime_keys(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """build_config 에 다시 넣기 전에 호출자 메타데이터를 뺀다."""
    out = dict(cfg)
    out.pop("seed", None)
    return out


def env_hash(env_config: Dict[str, Any]) -> str:
    """평가 설정의 지문. 같은 과제(시드·외형 제외)면 라운드가 달라도 같은 값이다.

    playground1·rehearsal1·round1 은 시드만 달라 지문이 같다 → round1 제출에
    playground1 로 학습한 체크포인트를 써도 된다. 반대로 R3(정밀) 체크포인트가
    R6(포획) 제출로 뽑히는 사고는 지문이 달라 막힌다.

    서버(backend/courses/ycs1003/evaluation.py `env_fingerprint`)가 rocket-env 없이 DB 의
    라운드 설정으로 같은 값을 계산할 수 있도록, 숫자를 모두 float 로 맞춘 JSON 의 해시다.
    """
    import hashlib

    from rocket_env.config import build_config

    def canon(x):
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return x
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, dict):
            return {k: canon(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [canon(v) for v in x]
        return x

    cfg = build_config(_strip_runtime_keys(env_config))
    cfg = {k: v for k, v in cfg.items() if k not in ("seed", "livery")}
    blob = json.dumps(canon(cfg), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def json_roundtrip(obj):
    return json.loads(json.dumps(obj))


def check_config(config: Dict[str, Any]) -> bool:
    """학습 설정과 평가 설정을 대조해 차이를 보여준다.

    task 불일치만 오류다 — 다른 과제를 학습한 정책은 채점 자체가 무의미하다.
    보상·성공조건 차이는 **경고만** 한다. 학습용 보상을 설계해 보는 것이
    과제의 일부이기 때문이다.
    """
    from rocket_env.config import validate_train_config

    try:
        train_cfg, eval_cfg = _resolve_env_config(config)
    except Exception as e:
        print(f"설정 해석 실패: {e}")
        return False

    ok, warnings, errors = validate_train_config(train_cfg, eval_cfg)
    print(f"학습 설정 점검 (task={train_cfg['task']}, 고도={train_cfg['init']['y']}m)")
    for msg in errors:
        print(f"   {msg}")
    for msg in warnings:
        print(f"   {msg}")
    if ok and not warnings:
        print("   평가 설정과 동일합니다.")
    elif ok:
        print("   → 경고는 막지 않습니다. 다만 **채점은 평가 설정으로** 이뤄집니다.")
    return ok


def _make_env(env_config: Dict[str, Any], render_mode: Optional[str] = None):
    import gymnasium as gym

    import rocket_env  # noqa: F401  (환경 등록)

    return gym.make("rocket-v0", render_mode=render_mode,
                    config=_strip_runtime_keys(env_config))


# ============================================================
# 5. 체크포인트
# ============================================================


def _checkpoint_paths(base: str) -> Dict[str, str]:
    return {"zip": f"{base}.zip", "meta": f"{base}.json", "obs_rms": f"{base}_obs_rms.npz"}


def _save_obs_rms(path: str, venv) -> None:
    """VecNormalize 의 관측 통계만 npz 로 남긴다.

    VecNormalize 객체 자체를 pickle 하면 numpy/SB3 버전이 다른 서버에서 못 연다.
    서버 평가기(evaluation.py `_obs_normalizer`)와 필드 이름이 같아야 한다.
    """
    import numpy as np

    np.savez(path, mean=venv.obs_rms.mean, var=venv.obs_rms.var,
             clip_obs=float(venv.clip_obs), epsilon=float(venv.epsilon))


def _load_obs_rms(path: str, venv) -> bool:
    import numpy as np

    if not os.path.exists(path):
        return False
    stats = np.load(path)
    venv.obs_rms.mean = stats["mean"]
    venv.obs_rms.var = stats["var"]
    return True


def _write_metadata(path: str, config: Dict[str, Any], train_cfg: Dict[str, Any],
                    eval_cfg: Dict[str, Any], score: float, steps: int) -> None:
    algo = str(config.get("algo", "DQN")).upper()
    round_id = config.get("round_id")
    json.dump({
        "algo": algo,
        "net_arch": (config.get("policy_kwargs") or {}).get("net_arch"),
        "activation_fn": (config.get("policy_kwargs") or {}).get("activation_fn_name"),
        # VecNormalize 는 PPO 에서만 쓴다(_make_train_env). DQN 에 True 를 남기면
        # 통계 파일이 없어 평가·제출이 막힌다.
        "obs_norm": bool(config.get("normalize_obs", False)) and algo == "PPO",
        "round_id": round_id,
        "preset": None if round_id else config.get("preset"),
        "env_hash": env_hash(eval_cfg),
        "task": train_cfg["task"],
        "init_y": train_cfg["init"]["y"],
        "score": score,
        "steps": steps,
        "saved_at": _now_str(),
        "helper_version": HELPER_VERSION,
    }, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def _checkpoint_meta(zip_path: str) -> Optional[Dict[str, Any]]:
    meta_path = zip_path.replace(".zip", ".json")
    if not os.path.exists(meta_path):
        return None
    try:
        return json.load(open(meta_path, encoding="utf-8"))
    except Exception:
        return None


def list_checkpoints(checkpoint_dir: str, verbose: bool = True) -> List[str]:
    """점수 높은 순으로 체크포인트를 나열한다."""
    files = glob.glob(os.path.join(checkpoint_dir, "checkpoint*.zip"))

    def score_of(path: str) -> float:
        meta = _checkpoint_meta(path)
        if meta and isinstance(meta.get("score"), (int, float)):
            return float(meta["score"])
        m = re.search(r"score_([-+]?\d*\.?\d+)", os.path.basename(path))
        return float(m.group(1)) if m else float("-inf")

    files.sort(key=score_of, reverse=True)
    if verbose:
        print(f"\n체크포인트 {len(files)}개 (점수 높은 순)")
        print("=" * 96)
        for i, path in enumerate(files):
            meta = _checkpoint_meta(path) or {}
            when = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%m-%d %H:%M")
            norm = "정규화O" if meta.get("obs_norm") else "정규화X"
            print(f" {i + 1:>2}. {'*' if '_best' in path else ' '} "
                  f"점수 {score_of(path):>7.1f} | {str(meta.get('algo', '?')):<4} "
                  f"{str(meta.get('net_arch', '?')):<14} {norm} | "
                  f"{str(meta.get('round_id') or meta.get('preset') or '?'):<18} | {when} | "
                  f"{os.path.basename(path)[:44]}")
        print("=" * 96)
    return files


def _print_candidates(files: List[str]) -> None:
    print(f"\n후보 체크포인트 {len(files)}개 (점수 높은 순, 상위 10개)")
    for i, path in enumerate(files[:10]):
        meta = _checkpoint_meta(path) or {}
        print(f" {i + 1:>2}. {'*' if '_best' in path else ' '} 점수 "
              f"{float(meta.get('score', float('nan'))):>7.1f} | "
              f"{str(meta.get('algo', '?')):<4} {meta.get('steps', '?')} steps | "
              f"{os.path.basename(path)[:52]}")


def _select_model(checkpoint_dir: str, auto_select_best: bool = True,
                  env_config: Optional[Dict[str, Any]] = None,
                  label: str = "") -> Optional[str]:
    """평가·제출에 쓸 체크포인트 경로를 고른다.

    `env_config` 를 주면 그 평가 설정으로 학습한 체크포인트(env_hash 일치)만 후보로
    삼는다. 한 폴더에 여러 라운드 체크포인트가 섞여 있어도 다른 과제의 모델이
    뽑히지 않게 하기 위해서다.
    """
    files = list_checkpoints(checkpoint_dir, verbose=env_config is None)
    if not files:
        print("체크포인트가 없습니다. 먼저 do_learn() 으로 학습하세요.")
        return None
    if env_config is not None:
        target = env_hash(env_config)
        matched = [f for f in files if (_checkpoint_meta(f) or {}).get("env_hash") == target]
        if not matched:
            print(f"{label or '이 라운드'} 평가 설정으로 학습한 체크포인트가 "
                  f"'{checkpoint_dir}' 에 없습니다.")
            print("   다른 라운드용 체크포인트만 있습니다 — 아래 목록을 확인하세요. "
                  "의도한 모델이라면 target_model_path 로 직접 지정하세요.")
            list_checkpoints(checkpoint_dir)
            return None
        if len(matched) < len(files):
            print(f"{label or '이 라운드'} 설정과 다른 체크포인트 "
                  f"{len(files) - len(matched)}개는 후보에서 뺐습니다.")
        files = matched
        _print_candidates(files)
    if auto_select_best:
        print(f"자동 선택: {os.path.basename(files[0])}")
        return files[0]
    raw = input("사용할 모델 번호 (엔터=1번): ").strip()
    idx = int(raw) - 1 if raw.isdigit() and 0 < int(raw) <= len(files) else 0
    return files[idx]


# ============================================================
# 6. 학습
# ============================================================

DEFAULT_CONFIG: Dict[str, Any] = {
    # 서버 평가와 동기화되는 값
    "round_id": None,          # 서버 라운드 id (권장). 없으면 preset 사용
    "preset": "landing-basic",
    # Tier 1 — 영향이 가장 큰 축
    "algo": "PPO",             # "DQN" | "PPO"
    "total_timesteps": 500_000,
    "learning_rate": 3e-4,
    "gamma": 0.999,
    "policy_kwargs": {"net_arch": [256, 256]},
    # Tier 2 — PPO
    "normalize_obs": True,     # 끄면 어려운 라운드가 무너진다 (docs/baselines.md)
    "normalize_reward": True,
    "n_steps": 2048,
    "batch_size": 256,
    "n_epochs": 10,
    "ent_coef": 0.01,
    "gae_lambda": 0.95,
    # Tier 2 — DQN
    "buffer_size": 200_000,
    "learning_starts": 5_000,
    "exploration_fraction": 0.1,
    "exploration_final_eps": 0.05,
    "target_update_interval": 10_000,
    "train_freq": 4,
    "gradient_steps": 1,
    # Tier 4 — 학습용 환경 변형 (평가는 서버 설정으로)
    "train_env_overrides": {},
    "livery": None,
    "seed": 0,
    "verbose": 0,
}


def make_config(**overrides) -> Dict[str, Any]:
    """기본 설정에 사용자 값을 얹은 config 를 만든다."""
    cfg = json_roundtrip(DEFAULT_CONFIG)
    cfg.update(overrides)
    return cfg


def _build_model(config: Dict[str, Any], env, log_dir: str):
    from stable_baselines3 import DQN, PPO

    algo = str(config.get("algo", "PPO")).upper()
    policy_kwargs = dict(config.get("policy_kwargs") or {})
    policy_kwargs.pop("activation_fn_name", None)

    if algo == "DQN":
        return DQN(
            "MlpPolicy", env, learning_rate=config["learning_rate"],
            buffer_size=config["buffer_size"], learning_starts=config["learning_starts"],
            batch_size=config.get("batch_size", 64), gamma=config["gamma"],
            train_freq=config["train_freq"], gradient_steps=config["gradient_steps"],
            target_update_interval=config["target_update_interval"],
            exploration_fraction=config["exploration_fraction"],
            exploration_final_eps=config["exploration_final_eps"],
            policy_kwargs=policy_kwargs, verbose=config["verbose"],
            seed=config["seed"], device="cpu", tensorboard_log=log_dir)
    if algo == "PPO":
        return PPO(
            "MlpPolicy", env, learning_rate=config["learning_rate"],
            gamma=config["gamma"], gae_lambda=config["gae_lambda"],
            n_steps=config["n_steps"], batch_size=config["batch_size"],
            n_epochs=config["n_epochs"], ent_coef=config["ent_coef"],
            policy_kwargs=policy_kwargs, verbose=config["verbose"],
            seed=config["seed"], device="cpu", tensorboard_log=log_dir)
    raise ValueError(f"algo 는 'DQN' 또는 'PPO' 여야 합니다: {config.get('algo')!r}")


def _tensorboard_dir(checkpoint_dir: str) -> Optional[str]:
    """TensorBoard 로그 경로. 미설치 환경에서는 None 을 준다.

    SB3 는 tensorboard_log 가 설정됐는데 패키지가 없으면 학습 시작 시점에
    ImportError 를 던진다. Colab 에는 기본 설치돼 있지만 로컬(VSCode 등)에는
    없는 경우가 많아, 그것 때문에 학습 자체가 막히면 안 된다.
    """
    try:
        import tensorboard  # noqa: F401
    except ImportError:
        print("tensorboard 미설치 — 학습 곡선 기록을 건너뜁니다 "
              "(pip install tensorboard 로 켤 수 있습니다).")
        return None
    return os.path.join(checkpoint_dir, "tensorboard",
                        f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")


def _make_train_env(config: Dict[str, Any], train_cfg: Dict[str, Any]):
    """학습용 환경. PPO + 정규화면 VecNormalize 로 감싼다."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    algo = str(config.get("algo", "PPO")).upper()
    norm_obs = bool(config.get("normalize_obs")) and algo == "PPO"
    norm_reward = bool(config.get("normalize_reward")) and algo == "PPO"

    def _factory():
        return Monitor(_make_env(train_cfg))

    if not (norm_obs or norm_reward):
        return _factory(), None

    venv = VecNormalize(DummyVecEnv([_factory]), norm_obs=norm_obs,
                        norm_reward=norm_reward, clip_obs=10.0)
    return venv, venv


def _make_callback(eval_cfg, checkpoint_dir, config, train_cfg, save_freq,
                   n_eval_episodes, venv):
    from stable_baselines3.common.callbacks import BaseCallback

    class SmartCheckpointCallback(BaseCallback):
        """save_freq 마다 평가하고 체크포인트(.zip/.json/_obs_rms.npz)를 남긴다.

        정규화를 쓰는 경우 통계까지 같이 저장하는 것이 핵심이다. 통계 없이
        가중치만 남기면 나중에 그 체크포인트를 평가·제출할 때 조용히 점수가
        무너진다.
        """

        def __init__(self):
            super().__init__(verbose=1)
            self.best_score = float("-inf")

        def _evaluate(self) -> float:
            env = _make_env(eval_cfg)
            total = 0.0
            for i in range(n_eval_episodes):
                obs, _ = env.reset(seed=90_000 + i)
                while True:
                    obs_in = venv.normalize_obs(obs) if venv is not None and venv.norm_obs else obs
                    action, _ = self.model.predict(obs_in, deterministic=True)
                    obs, reward, term, trunc, _ = env.step(int(action))
                    total += float(reward)
                    if term or trunc:
                        break
            env.close()
            return total / n_eval_episodes

        def _on_step(self) -> bool:
            if self.n_calls % save_freq != 0:
                return True
            was_training = None
            if venv is not None:
                was_training, venv.training = venv.training, False
            try:
                score = self._evaluate()
            finally:
                if venv is not None:
                    venv.training = was_training

            sid = global_auth_user.get("student_id", "anon")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = os.path.join(
                checkpoint_dir,
                f"checkpoint_{sid}_{stamp}_{self.num_timesteps}_score_{score:.1f}")
            self._save(base, score)
            print(f"\n[저장] {os.path.basename(base)}.zip (점수 {score:.2f})")

            if score > self.best_score:
                self.best_score = score
                self._save(base + "_best", score)
                print(f"[최고 기록 갱신] {os.path.basename(base)}_best.zip")
            return True

        def _save(self, base: str, score: float) -> None:
            paths = _checkpoint_paths(base)
            self.model.save(paths["zip"])
            _write_metadata(paths["meta"], config, train_cfg, eval_cfg, score,
                            self.num_timesteps)
            if venv is not None and venv.norm_obs:
                _save_obs_rms(paths["obs_rms"], venv)

    return SmartCheckpointCallback()


def do_learn(config: Dict[str, Any], checkpoint_dir: str,
             resume_from: Optional[str] = None, save_freq: int = 20_000,
             n_eval_episodes: int = 20):
    """학습을 돌린다.

    Args:
        config: make_config() 로 만든 설정
        checkpoint_dir: 체크포인트 저장 폴더
        resume_from: 이어 학습할 체크포인트 .zip 경로 (None 이면 새로 시작)
        save_freq: 몇 스텝마다 저장·평가할지
        n_eval_episodes: 저장 시 평가 판 수 (best 선정용). 2026-11 실측: 5판으로 고르면
            참값보다 1~20점 과대평가된 체크포인트가 뽑혀 20판으로 올렸다.
            제출 직전에는 shortlist() 로 상위 후보를 더 많은 판으로 다시 재세요.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    if not check_config(config):
        print("설정 오류로 학습을 중단합니다.")
        return None

    train_cfg, eval_cfg = _resolve_env_config(config)
    env, venv = _make_train_env(config, train_cfg)
    log_dir = _tensorboard_dir(checkpoint_dir)

    if resume_from:
        from stable_baselines3 import DQN, PPO

        cls = PPO if str(config.get("algo", "PPO")).upper() == "PPO" else DQN
        print(f"이어 학습: {os.path.basename(resume_from)}")
        model = cls.load(resume_from, env=env, device="cpu")
        model.tensorboard_log = log_dir
        if venv is not None and venv.norm_obs:
            restored = _load_obs_rms(resume_from.replace(".zip", "_obs_rms.npz"), venv)
            print("   관측 정규화 통계 복원" if restored
                  else "   통계 파일이 없어 새로 수집합니다 (초반 성능이 흔들릴 수 있음)")
    else:
        model = _build_model(config, env, log_dir)
        print(f"🆕 새 모델: {config['algo']} net_arch={config['policy_kwargs'].get('net_arch')}")

    submit_log(f"[Training Started] algo={config['algo']} "
               f"round={config.get('round_id') or config.get('preset')} "
               f"steps={config['total_timesteps']} "
               f"net_arch={config['policy_kwargs'].get('net_arch')} "
               f"lr={config['learning_rate']} gamma={config['gamma']}")

    callback = _make_callback(eval_cfg, checkpoint_dir, config, train_cfg,
                              save_freq, n_eval_episodes, venv)
    print(f"\n학습 시작 — {config['total_timesteps']:,} 스텝, "
          f"{save_freq:,} 스텝마다 {n_eval_episodes}판 평가")
    model.learn(total_timesteps=config["total_timesteps"], callback=callback,
                reset_num_timesteps=not resume_from)
    print("학습 종료")

    submit_log(f"[Training Finished] best_score={callback.best_score:.2f}")
    return model


# ============================================================
# 7. 평가
# ============================================================


def _load_for_eval(model_path: str):
    """체크포인트 → (model, normalize_obs 함수 또는 None)."""
    from stable_baselines3 import DQN, PPO

    meta = _checkpoint_meta(model_path) or {}
    algo = str(meta.get("algo", "PPO")).upper()
    cls = PPO if algo == "PPO" else DQN
    model = cls.load(model_path, device="cpu")

    if not meta.get("obs_norm") or algo != "PPO":
        return model, None

    import numpy as np

    npz_path = model_path.replace(".zip", "_obs_rms.npz")
    if not os.path.exists(npz_path):
        print(f"관측 정규화 통계({os.path.basename(npz_path)})가 없습니다.")
        print("   이 모델은 정규화를 쓰고 학습됐으므로 통계 없이는 제대로 평가되지 않습니다.")
        return None, None
    stats = np.load(npz_path)
    mean, var = stats["mean"], stats["var"]
    clip_obs = float(stats["clip_obs"]) if "clip_obs" in stats else 10.0
    epsilon = float(stats["epsilon"]) if "epsilon" in stats else 1e-8

    def normalize(obs):
        return np.clip((obs - mean) / np.sqrt(var + epsilon),
                       -clip_obs, clip_obs).astype(np.float32)

    return model, normalize


def run_local_evaluation(round_id: str, checkpoint_dir: str,
                         auto_select_best: bool = True,
                         target_model_path: Optional[str] = None):
    """playground 라운드를 로컬에서 평가한다. 정식 라운드는 서버 전용이다."""
    if not _require_auth():
        return None, None, None

    info = get_round(round_id)
    if info is None:
        return None, None, None
    if info.get("round_type") != "playground":
        print(f"'{round_id}' 는 정식/리허설 라운드입니다 — 로컬 평가를 쓸 수 없습니다.")
        print("   playground 에서 충분히 시험한 뒤 submit_model_to_server() 로 제출하세요.")
        return None, None, None

    env_config = info["env_config"]
    n_episodes = int(info.get("n_episodes") or 20)
    base_seed = env_config.get("seed")

    model_path = target_model_path or _select_model(checkpoint_dir, auto_select_best,
                                                     env_config, round_id)
    if model_path is None:
        return None, None, None
    model, normalize = _load_for_eval(model_path)
    if model is None:
        return None, None, None

    env = _make_env(env_config)
    scores: List[float] = []
    outcomes: List[bool] = []
    print(f"{n_episodes}판 평가 중...")
    for i in range(n_episodes):
        obs, _ = env.reset(seed=int(base_seed) + i if base_seed is not None else None)
        total, info_d = 0.0, {}
        while True:
            action, _ = model.predict(normalize(obs) if normalize else obs,
                                      deterministic=True)
            obs, reward, term, trunc, info_d = env.step(int(action))
            total += float(reward)
            if term or trunc:
                break
        scores.append(total)
        outcomes.append(bool(info_d.get("is_success")))
        impact = info_d.get("impact_speed")
        impact_str = "" if impact is None else f"  접지 {impact:.1f} m/s"
        print(f"   - Ep {i + 1:>3}: {total:7.2f}  {info_d.get('outcome')}{impact_str}")
    env.close()

    mean_score = sum(scores) / len(scores)
    rate = sum(outcomes) / len(outcomes) * 100
    print(f"평균 점수 {mean_score:.2f} | 성공률 {rate:.1f}%")
    return scores, outcomes, env_config


def _rollout(model, normalize, env_config: Dict[str, Any], n_episodes: int, seed_base: int):
    env = _make_env(env_config)
    scores: List[float] = []
    outcomes: List[bool] = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + i)
        total, info_d = 0.0, {}
        while True:
            action, _ = model.predict(normalize(obs) if normalize else obs, deterministic=True)
            obs, reward, term, trunc, info_d = env.step(int(action))
            total += float(reward)
            if term or trunc:
                break
        scores.append(total)
        outcomes.append(bool(info_d.get("is_success")))
    env.close()
    return scores, outcomes


SHORTLIST_SEED_BASE = 50_000   # 학습 중 자기평가(90_000~)와 겹치지 않게


def shortlist(round_id: str, checkpoint_dir: str, top_k: int = 5,
              n_episodes: int = 100) -> Optional[str]:
    """제출 직전, 자기평가 상위 top_k 체크포인트를 n_episodes 판으로 다시 재서 최고를 고른다.

    학습 중 자기평가는 적은 판수라 운 좋게 높게 나온 체크포인트가 1등이 되기 쉽다
    (2026-11 실측: 상위 5개를 100판으로 다시 재서 고르면 평균 1~11점 더 높았다).
    라운드 채점 방식대로 비교한다 — 통과 라운드는 성공률, 순위 라운드는 평균−0.1·표준편차.

    반환한 경로를 submit_model_to_server(..., target_model_path=경로) 로 제출하세요.
    """
    import statistics

    info = get_round(round_id)
    if info is None:
        return None
    env_config = info.get("env_config") or {}
    qual = str(info.get("round_type", "")).startswith("qual")
    target = env_hash(env_config)
    files = [f for f in list_checkpoints(checkpoint_dir, verbose=False)
             if (_checkpoint_meta(f) or {}).get("env_hash") == target and "_best" not in f]
    if not files:
        print(f"'{round_id}' 평가 설정으로 학습한 체크포인트가 없습니다.")
        return None
    cands = files[:top_k]
    print(f"상위 {len(cands)}개를 {n_episodes}판씩 다시 평가합니다 ({round_id}, "
          f"{'성공률' if qual else '평균−0.1·표준편차'} 기준)")
    best, best_val = None, float("-inf")
    for path in cands:
        model, normalize = _load_for_eval(path)
        if model is None:
            continue
        scores, outcomes = _rollout(model, normalize, env_config, n_episodes, SHORTLIST_SEED_BASE)
        mean = statistics.mean(scores)
        pen = mean - 0.1 * statistics.pstdev(scores)
        rate = sum(outcomes) / len(outcomes)
        val = rate if qual else pen
        meta = _checkpoint_meta(path) or {}
        print(f"   자기평가 {float(meta.get('score', float('nan'))):7.1f} → 재평가 "
              f"{'성공률 %.0f%%' % (rate * 100) if qual else '%.1f' % pen} "
              f"(평균 {mean:.1f}, 성공률 {rate:.0%}) | {os.path.basename(path)[:48]}")
        if val > best_val:
            best, best_val = path, val
    if best:
        print(f"선택: {os.path.basename(best)}")
    return best


def submit_local_scores(round_id: str, episode_scores: List[float],
                        episode_outcomes: Optional[List[bool]] = None) -> bool:
    """playground 로컬 평가 점수를 서버에 올린다."""
    if not _require_auth():
        return False
    payload = {
        "student_id": global_auth_user["student_id"],
        "student_name": global_auth_user.get("student_name"),
        "student_nickname": global_auth_user.get("student_nickname"),
        "round_id": round_id,
        "episode_scores": episode_scores,
        "episode_outcomes": episode_outcomes,
        "algorithm_name": global_auth_user.get("last_algo", "PPO"),
        "comment": global_auth_user.get("comment"),
    }
    try:
        r = requests.post(f"{SUBMIT_SERVER_URL}/api/ycs1003/submit_scores",
                          json=payload, headers=_get_auth_headers(), timeout=30)
    except Exception as e:
        print(f"오류: {e}")
        return False
    if r.status_code == 200:
        print(f"제출 성공! 순위: {r.json().get('leaderboard_rank')}")
        return True
    if r.status_code == 403:
        print("제출 불가: 마감 시간이 지났습니다.")
    else:
        print(f"제출 실패 ({r.status_code}): {r.text[:200]}")
    return False


# ============================================================
# 8. 영상
# ============================================================


def make_video(round_id_or_preset: str, checkpoint_dir: str,
               auto_select_best: bool = True, n_episodes: int = 8,
               out: str = "rocket.mp4", fps: int = 20):
    """가장 잘한 에피소드를 골라 mp4 로 만든다 (Colab 이면 자동 재생)."""
    from rocket_env.config import PRESETS, build_config

    try:
        import imageio
    except ImportError:
        print("imageio 가 없습니다: pip install imageio imageio-ffmpeg")
        return None

    info = get_round(round_id_or_preset) if not round_id_or_preset.startswith("landing") \
        and round_id_or_preset != "catch" else None
    env_config = info["env_config"] if info else build_config(PRESETS[round_id_or_preset])

    model_path = _select_model(checkpoint_dir, auto_select_best, env_config,
                               round_id_or_preset)
    if model_path is None:
        return None
    model, normalize = _load_for_eval(model_path)
    if model is None:
        return None

    env = _make_env(env_config, render_mode="rgb_array")
    best = None
    for i in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + i)
        frames, info_d = [env.render()], {}
        while True:
            action, _ = model.predict(normalize(obs) if normalize else obs,
                                      deterministic=True)
            obs, _, term, trunc, info_d = env.step(int(action))
            frames.append(env.render())
            if term or trunc:
                break
        key = (bool(info_d.get("is_success")), -(info_d.get("impact_speed") or 1e9))
        if best is None or key > best[0]:
            best = (key, frames, info_d)
    env.close()

    imageio.mimsave(out, best[1], fps=fps)
    print(f"{out} — {best[2].get('outcome')} "
          f"{'성공' if best[2].get('is_success') else '실패'}")

    if _IS_COLAB:
        from base64 import b64encode

        from IPython.display import HTML, display

        b64 = b64encode(open(out, "rb").read()).decode()
        display(HTML(f'<video width=640 controls autoplay loop muted '
                     f'src="data:video/mp4;base64,{b64}"></video>'))
    return out


# ============================================================
# 9. 제출
# ============================================================


def package_model(model_path: str, output_path: str = "submission_model.zip") -> Optional[str]:
    """체크포인트를 서버가 읽는 제출 포맷으로 다시 포장한다.

    SB3 모델을 통째로 보내지 않는 이유는 numpy/torch 버전이 학생 환경과 서버에서
    다르기 때문이다. 가중치(state_dict)와 구조만 싣는다. 정규화를 썼다면 통계
    npz 도 함께 넣는다 — 빠지면 서버가 평가를 거부한다(조용히 틀린 점수를
    주는 것보다 낫다).
    """
    import torch

    meta = _checkpoint_meta(model_path) or {}
    algo = str(meta.get("algo", "PPO")).upper()
    model, _ = _load_for_eval(model_path)
    if model is None:
        return None

    config_data = {
        "algo": algo,
        "net_arch": meta.get("net_arch"),
        "activation_fn": meta.get("activation_fn"),
        "obs_norm": bool(meta.get("obs_norm")) and algo == "PPO",
        "preset": meta.get("preset"),
        "round_id": meta.get("round_id"),
        "env_hash": meta.get("env_hash"),
        "helper_version": HELPER_VERSION,
    }

    npz_path = model_path.replace(".zip", "_obs_rms.npz")
    if config_data["obs_norm"] and not os.path.exists(npz_path):
        print(f"정규화 통계({os.path.basename(npz_path)})가 없어 제출할 수 없습니다.")
        return None

    with zipfile.ZipFile(output_path, "w") as zf:
        zf.writestr("model_config.json", json.dumps(config_data, ensure_ascii=False, indent=2))
        buf = io.BytesIO()
        torch.save(model.policy.state_dict(), buf)
        zf.writestr("policy_weights.pth", buf.getvalue())
        if config_data["obs_norm"]:
            zf.write(npz_path, "obs_rms.npz")

    size_kb = os.path.getsize(output_path) / 1024
    print(f"제출 파일 생성: {output_path} ({size_kb:.0f} KB, {algo}"
          f"{', 정규화 통계 포함' if config_data['obs_norm'] else ''})")
    return output_path


def _model_for_round(round_id: str, checkpoint_dir: str, auto_select_best: bool,
                     target_model_path: Optional[str]) -> Optional[str]:
    """라운드 하나에 제출할 체크포인트. 라운드 평가 설정과 다른 과제의 모델은 고르지 않는다."""
    info = get_round(round_id)
    if info is None:
        return None
    env_config = info.get("env_config") or {}
    if target_model_path is None:
        return _select_model(checkpoint_dir, auto_select_best, env_config, round_id)

    meta = _checkpoint_meta(target_model_path)
    if not meta:
        # .json 이 없으면 정규화 여부·과제 지문을 모른다. 그대로 포장하면 정규화 없이
        # 평가돼 기회만 쓰고 엉뚱한 점수가 나온다.
        print(f"{os.path.basename(target_model_path)} 옆에 같은 이름의 .json 이 없어 제출할 수 없습니다. "
              "체크포인트의 .zip·.json·_obs_rms.npz 세 파일을 함께 두세요.")
        return None
    if meta.get("env_hash") and meta["env_hash"] != env_hash(env_config):
        print(f"지정한 모델은 '{round_id}' 와 다른 평가 설정"
              f"({meta.get('round_id') or meta.get('preset')})으로 학습됐습니다. "
              "의도한 것이 맞는지 확인하세요.")
    return target_model_path


def submit_model_to_server(rounds, config: Optional[Dict[str, Any]], checkpoint_dir: str,
                           auto_select_best: bool = True,
                           target_model_path: Optional[str] = None) -> None:
    """라운드마다 맞는 체크포인트를 골라 포장하고 제출한다."""
    if not _require_auth():
        return
    if isinstance(rounds, str):
        rounds = [rounds]

    url = f"{SUBMIT_SERVER_URL}/api/ycs1003/submit_model"
    for round_id in rounds:
        model_path = _model_for_round(round_id, checkpoint_dir, auto_select_best,
                                      target_model_path)
        if model_path is None:
            print(f"   [{round_id}] 건너뜀")
            continue
        print(f"[{round_id}] 제출 모델: {os.path.basename(model_path)}")
        packaged = package_model(model_path)
        if not packaged:
            continue

        meta = _checkpoint_meta(model_path) or {}
        algorithm_name = str(meta.get("algo", "PPO")).upper()
        global_auth_user["last_algo"] = algorithm_name
        try:
            print(f"'{round_id}' 에 업로드 중...")
            with open(packaged, "rb") as f:
                resp = requests.post(
                    url,
                    data={
                        "student_id": global_auth_user["student_id"],
                        "student_name": global_auth_user.get("student_name") or "",
                        "student_nickname": global_auth_user.get("student_nickname") or "",
                        "round_id": round_id,
                        "comment": global_auth_user.get("comment") or "",
                        "algorithm_name": algorithm_name,
                        "hyperparameters": json.dumps(config or {}, ensure_ascii=False,
                                                      default=str),
                    },
                    files={"file": (os.path.basename(packaged), f, "application/zip")},
                    headers=_get_auth_headers(), timeout=120)

            if resp.status_code == 200:
                body = resp.json()
                left = body.get("attempts_left")
                print(f"   [{round_id}] 제출 성공! (대기열 {body.get('queue_position')}"
                      f"{'' if left is None else f', 남은 기회 {left}회'})")
                if body.get("worker_alive") is False:
                    print("   평가 워커가 꺼져 있어 채점은 나중에 처리됩니다.")
            elif resp.status_code == 403:
                print(f"   [{round_id}] 제출 불가: "
                      f"{_detail(resp, '마감되었거나 시작 전입니다')}")
            elif resp.status_code == 409:
                print(f"   [{round_id}] 제출 불가: "
                      f"{_detail(resp, '이 라운드의 제출 기회를 모두 썼습니다')}")
            else:
                print(f"   [{round_id}] 실패 ({resp.status_code}): {resp.text[:200]}")
        except Exception as e:
            print(f"   [{round_id}] 업로드 오류: {e}")
        finally:
            if os.path.exists(packaged):
                os.remove(packaged)
    print("임시 파일 정리 완료.")


def _detail(resp, fallback: str) -> str:
    try:
        return resp.json().get("detail", fallback)
    except Exception:
        return fallback
