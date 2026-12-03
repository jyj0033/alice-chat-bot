"""
爱丽丝 (Alice) - Web 管理面板
"""
import asyncio
import json
import logging
import os
import secrets
import sqlite3
from collections import deque
from pathlib import Path

from fastapi import Depends, FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import uvicorn
import yaml
from core.config_store import load_config as load_config_file, mask_secrets, save_config as save_config_file
from modules.llm.usage import site_label

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "config" / "config.yaml"

_dashboard_basic_auth = HTTPBasic(auto_error=False)

# 只允许面板保存这些功能路由，避免把任意字段误写入运行配置。
LLM_ROUTE_KEYS = (
    "reply",
    "conversation_judge",
    "reply_review",
    "meme_review",
    "search",
    "vision",
    "digest",
    "group_analysis",
    "profile",
    "mbti",
    "slang",
    "expression_learning",
)
MINIMAX_OPENAI_BASE_URL = "https://api.minimax.cn/v1"


def normalize_minimax_provider(provider):
    """让面板展示的旧 MiniMax 配置也统一到 OpenAI 兼容入口。"""
    normalized = dict(provider or {})
    provider_type = str(normalized.get("provider_type") or "openai_compatible").lower()
    base_url = str(normalized.get("base_url") or "").lower()
    model = str(normalized.get("model") or "").lower()
    if (
        provider_type == "minimax"
        or "api.minimaxi.com" in base_url
        or "api.minimax.cn" in base_url
        or ("minimax" in model and provider_type in {"anthropic", "claude"})
    ):
        normalized["provider_type"] = "openai_compatible"
        normalized["base_url"] = MINIMAX_OPENAI_BASE_URL
    else:
        # provider_type 为空串时上面已兜底成 openai_compatible，这里必须写回。
        # 否则 create_provider('') 会抛 "Unknown provider type"，
        # 面板「测试」按钮就是这么坏的（运行时 main.py 的
        # _normalize_llm_provider_config 是同样处理，两边要一致）。
        normalized["provider_type"] = provider_type
    return normalized


async def require_dashboard_auth(
    credentials: HTTPBasicCredentials | None = Depends(_dashboard_basic_auth),
) -> None:
    username = os.environ.get("ALICE_DASHBOARD_USERNAME", "admin")
    password = os.environ.get("ALICE_DASHBOARD_PASSWORD", "")
    if not password:
        raise HTTPException(status_code=503, detail="Dashboard password is not configured")

    challenge = {"WWW-Authenticate": 'Basic realm="Alice dashboard"'}
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required", headers=challenge)

    username_ok = secrets.compare_digest(
        credentials.username.encode("utf-8"), username.encode("utf-8")
    )
    password_ok = secrets.compare_digest(
        credentials.password.encode("utf-8"), password.encode("utf-8")
    )
    if not (username_ok and password_ok):
        raise HTTPException(status_code=401, detail="Invalid credentials", headers=challenge)


app = FastAPI(
    title="爱丽丝 - Alice",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    dependencies=[Depends(require_dashboard_auth)],
)
bot_instance = None
LOG_BUFFER = deque(maxlen=1000)


class DashboardLogHandler(logging.Handler):
    """保留最近日志，未配置文件日志时仍可在 Web 页面查看。"""

    def emit(self, record):
        try:
            LOG_BUFFER.append(self.format(record))
        except Exception:
            self.handleError(record)


_dashboard_log_handler = DashboardLogHandler()
_dashboard_log_handler.setFormatter(logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
))
logging.getLogger().addHandler(_dashboard_log_handler)


def set_bot(bot):
    global bot_instance, CONFIG_FILE
    bot_instance = bot
    # 与 Bot 实际加载路径保持一致，兼容 `main.py -c custom.yaml`。
    CONFIG_FILE = Path(bot.config_path)


def load_config():
    return load_config_file(CONFIG_FILE)


def save_config(cfg):
    save_config_file(cfg, CONFIG_FILE)


def reload_bot_runtime() -> bool:
    """让 Web 保存的 Provider/Token 配置立即作用于当前进程。"""
    if not bot_instance or not hasattr(bot_instance, "apply_runtime_config"):
        return False
    try:
        bot_instance.apply_runtime_config()
        return True
    except Exception:
        logger.exception("Web 配置热更新失败")
        return False


def deep_merge(base, changes):
    """递归合并配置，页面只提交某个子面板时不丢失同级高级参数。"""
    result = dict(base) if isinstance(base, dict) else {}
    for key, value in (changes or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def strip_removed_personality_fields(config):
    """清理已移除的固定口头禅和文字 Emoji 配置。

    旧配置仍可能保留这些键。运行时已经不再使用它们，Web 保存时顺便移除，
    避免面板继续暴露出实际上不会生效的选项。
    """
    if not isinstance(config, dict):
        return config
    personality = config.get("personality")
    if not isinstance(personality, dict):
        return config
    for key in ("catchphrases", "emoji_set"):
        personality.pop(key, None)
    style = personality.get("speaking_style")
    if isinstance(style, dict):
        for key in (
            "common_words",
            "filler_words",
            "filler_frequency",
            "use_emoji",
            "emoji_frequency",
        ):
            style.pop(key, None)
    return config


def normalize_llm_config(config):
    """把旧版扁平 llm 配置映射为 Provider 结构。"""
    raw = config.get('llm', {}) if isinstance(config, dict) else {}
    if not isinstance(raw, dict):
        return {}
    legacy_keys = {'api_key', 'base_url', 'model', 'provider_type'}
    if legacy_keys.intersection(raw) and not any(
        isinstance(value, dict) for value in raw.values()
    ):
        normalized = {'primary': dict(raw)}
        config['llm'] = normalized
        return normalized
    return raw


HTML_CONTENT = open(BASE_DIR / "templates" / "dashboard.html", 'r', encoding='utf-8').read()


@app.get("/")
async def root():
    return HTMLResponse(content=HTML_CONTENT)


# API 端点
@app.get("/api/config")
async def get_config():
    config = strip_removed_personality_fields(load_config())
    normalize_llm_config(config)
    return mask_secrets(config)


PERSONAS_DIR = BASE_DIR / "config" / "personas"


@app.get("/api/groups/discovered")
async def discovered_groups():
    """列出记忆库里出现过、但 config.yaml 里还没配置的群。

    官方通道下群的标识是 group_openid，用户无法从群号反推，只能等群里
    有消息推过来才知道。这个接口把「见过但没配」的群捞出来，面板就能
    直接给它们配人格，不用去日志里翻 openid。
    """
    config = load_config()
    configured = set((config.get("groups") or {}).keys())
    found: dict[str, dict] = {}

    # 来源一：机器人被拉进群时记下的 openid（还没人发言也能看到）
    seen_file = BASE_DIR / "data" / "groups_seen.json"
    if seen_file.exists():
        try:
            seen = json.loads(seen_file.read_text(encoding="utf-8") or "{}")
        except Exception:
            seen = {}
        if isinstance(seen, dict):
            for gid, info in seen.items():
                if not isinstance(info, dict) or info.get("action") == "del":
                    continue
                found[str(gid)] = {
                    "group_id": str(gid),
                    "message_count": 0,
                    "last_seen": info.get("at"),
                    "legacy": str(gid).isdigit(),
                }

    db_path = BASE_DIR / "data" / "memory.db"
    if not db_path.exists():
        return {"groups": [g for k, g in found.items() if k not in configured]}

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            rows = conn.execute(
                "SELECT source_session, COUNT(*) AS n, MAX(created_at) AS last_at "
                "FROM memories WHERE source_session LIKE 'group_%' "
                "GROUP BY source_session ORDER BY last_at DESC"
            ).fetchall()
        finally:
            conn.close()
    except Exception as exc:
        logger.warning(f"查询已发现的群失败：{exc}")
        return {"groups": [g for k, g in found.items() if k not in configured]}

    for sid, count, last_at in rows:
        gid = str(sid or "")[len("group_"):]
        if not gid:
            continue
        prev = found.get(gid) or {}
        found[gid] = {
            "group_id": gid,
            "message_count": count,
            "last_seen": last_at or prev.get("last_seen"),
            "legacy": gid.isdigit(),
        }

    items = [g for k, g in found.items() if k not in configured]
    items.sort(key=lambda g: (g["legacy"], -(g["message_count"] or 0)))
    return {"groups": items}


@app.get("/api/personas")
async def list_personas():
    """列出 config/personas/*.yaml，供面板「载入模板」使用。"""
    items = []
    if PERSONAS_DIR.is_dir():
        for path in sorted(PERSONAS_DIR.glob("*.yaml")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            prompt = str(data.get("persona_prompt") or "")
            if not prompt.strip():
                continue
            # 取第一句真正的正文当预览：跳过标题行和过短的行
            preview = ""
            for line in prompt.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or len(line) < 8:
                    continue
                preview = line[:60]
                break
            items.append({
                "name": path.stem,
                "preview": preview,
                "persona_prompt": prompt,
                "speaking_style": data.get("speaking_style") or {},
            })
    return {"personas": items}


@app.post("/api/config")
async def update_config(request: Request):
    try:
        data = await request.json()
        current = load_config()

        # LLM 配置 - 支持多 provider
        if 'llm' in data:
            llm = normalize_llm_config(current)
            current['llm'] = llm
            for name, provider_data in data['llm'].items():
                if isinstance(provider_data, dict):
                    provider = llm.setdefault(name, {})
                    if provider_data.get('api_key') and not str(provider_data['api_key']).startswith('*'):
                        provider['api_key'] = provider_data['api_key']
                    for key in ['base_url', 'model', 'temperature', 'max_tokens', 'top_p', 'timeout', 'provider_type', 'enabled']:
                        if key in provider_data:
                            provider[key] = provider_data[key]

        # LLM 功能路由只引用已配置的 Provider 名称，不重复保存模型参数。
        if 'llm_routing' in data and isinstance(data['llm_routing'], dict):
            routing = current.get('llm_routing', {})
            if not isinstance(routing, dict):
                routing = {}
            for key in LLM_ROUTE_KEYS:
                if key not in data['llm_routing']:
                    continue
                value = data['llm_routing'][key]
                routing[key] = str(value or '').strip()
            current['llm_routing'] = routing

        # QQ 配置
        if 'qq' in data:
            qq = current.setdefault('qq', {})
            for key in ['ws_url', 'ws_host', 'ws_port', 'access_token', 'self_id']:
                if key in data['qq']:
                    value = data['qq'][key]
                    if key == 'access_token' and str(value).startswith('*'):
                        continue
                    qq[key] = value

        # 发言设置
        if 'speaking' in data:
            current['speaking'] = deep_merge(current.get('speaking', {}), data['speaking'])

        # 记忆设置
        if 'memory' in data:
            current_mem = current.get('memory', {})
            # 深合并 embedding，保留未变动的 key
            if isinstance(data['memory'].get('embedding'), dict):
                new_emb = data['memory']['embedding'].copy()
                if new_emb.get('api_key', '').startswith('*'):
                    old_emb = current_mem.get('embedding', {})
                    new_emb['api_key'] = old_emb.get('api_key', '')
                data['memory']['embedding'] = new_emb
            current['memory'] = deep_merge(current_mem, data['memory'])

        # 本地表情库配置
        if 'meme_manager' in data:
            current['meme_manager'] = deep_merge(
                current.get('meme_manager', {}), data['meme_manager']
            )

        # Bot 基本信息
        if 'bot' in data:
            current['bot'] = {**current.get('bot', {}), **data['bot']}

        # 人格配置
        if 'personality' in data:
            current['personality'] = deep_merge(
                current.get('personality', {}), data['personality']
            )

        # 群组设置：按群合并，避免「发言设置」保存时把该群的人格等字段整块抹掉；
        # 提交里没出现的群视为删除。
        if 'groups' in data:
            submitted = data['groups'] or {}
            existing = current.get('groups') or {}
            merged_groups = {}
            for gid, group_cfg in submitted.items():
                base = existing.get(gid) or {}
                merged_groups[gid] = (
                    deep_merge(base, group_cfg) if isinstance(group_cfg, dict) else group_cfg
                )
            current['groups'] = merged_groups

        # 情感系统设置
        if 'emotion' in data:
            current['emotion'] = deep_merge(current.get('emotion', {}), data['emotion'])

        # 注意力系统设置
        if 'attention' in data:
            current['attention'] = deep_merge(current.get('attention', {}), data['attention'])

        # 疲劳系统设置
        if 'fatigue' in data:
            current['fatigue'] = deep_merge(current.get('fatigue', {}), data['fatigue'])

        # 冷却系统设置
        if 'cooldown' in data:
            current['cooldown'] = deep_merge(current.get('cooldown', {}), data['cooldown'])

        # 思考延迟设置
        if 'thinking' in data:
            current['thinking'] = deep_merge(current.get('thinking', {}), data['thinking'])

        # 打字风格设置
        if 'typing_style' in data:
            current['typing_style'] = deep_merge(current.get('typing_style', {}), data['typing_style'])

        if 'conversation_floor' in data:
            current['conversation_floor'] = deep_merge(
                current.get('conversation_floor', {}), data['conversation_floor']
            )

        # 群聊目标/接话判断器：由主进程热替换，保存后立即生效。
        if 'conversation_judge' in data:
            current['conversation_judge'] = deep_merge(
                current.get('conversation_judge', {}), data['conversation_judge']
            )

        if 'rich_media' in data:
            current['rich_media'] = deep_merge(
                current.get('rich_media', {}), data['rich_media']
            )

        # 图片/视觉模型配置
        if 'image' in data:
            current_image = current.get('image', {})
            if isinstance(data['image'].get('vision'), dict):
                new_vision = data['image']['vision'].copy()
                if str(new_vision.get('api_key', '')).startswith('*'):
                    new_vision['api_key'] = (current_image.get('vision') or {}).get('api_key', '')
                data['image']['vision'] = new_vision
            current['image'] = deep_merge(current_image, data['image'])

        strip_removed_personality_fields(current)
        save_config(current)
        runtime_reloaded = reload_bot_runtime()
        return {
            "success": True,
            "message": (
                "配置已保存并已应用"
                if runtime_reloaded
                else "配置已保存，部分设置将在重启后生效"
            ),
            "runtime_reloaded": runtime_reloaded,
        }
    except Exception as e:
        return {"success": False, "error": str(e) if e else "Unknown error"}


@app.get("/api/status")
async def get_status():
    if not bot_instance:
        return {"status": "not_initialized", "running": False}
    rich_media = {}
    recognition_history = []
    if bot_instance.qq_adapter:
        enricher = getattr(bot_instance.qq_adapter, 'rich_media_enricher', None)
        if enricher:
            rich_media = enricher.statistics()
            try:
                recognition_history = enricher.recognition_history(20)
            except Exception as e:
                logger.warning("获取识别历史失败：%s", e)
    emotion = {
        "energy": 0.7,
        "engagement": 0.5,
        "mood": 0.5,
        "emotion": "neutral",
    }
    manager = getattr(bot_instance, 'emotional_manager', None)
    states = getattr(manager, '_states', {}) if manager else {}
    if states:
        # 仪表盘展示最近活跃会话的状态，比固定默认值更能反映当前运行情况。
        latest = max(states.values(), key=lambda state: state._last_update or 0)
        mood_values = {
            "happy": 0.8,
            "excited": 0.9,
            "calm": 0.6,
            "neutral": 0.5,
            "anxious": 0.35,
            "bored": 0.25,
            "tired": 0.2,
        }
        emotion = {
            "energy": latest.energy,
            "engagement": latest.engagement,
            "mood": mood_values.get(latest.current_emotion.value, 0.5),
            "emotion": latest.current_emotion.value,
        }

    llm_health = {}
    health = getattr(bot_instance, 'llm_health', None)
    if health is not None:
        try:
            llm_health = health.snapshot()
        except Exception as e:
            logger.warning("获取模型健康状态失败：%s", e)

    return {
        "status": "running" if bot_instance._running else "stopped",
        "running": bot_instance._running,
        "qq": {
            "connected": bot_instance.qq_adapter.is_connected if bot_instance.qq_adapter else False,
            "messages_sent": bot_instance.qq_adapter.messages_sent if bot_instance.qq_adapter else 0,
            "messages_received": bot_instance.qq_adapter.messages_received if bot_instance.qq_adapter else 0,
            # 发送端频控：被本地限速拦下、或被官方限频拒收的次数都在这儿，
            # 「它怎么不回话」先看这里。
            "rate_limit": (
                bot_instance.qq_adapter.rate_limiter.stats()
                if getattr(bot_instance.qq_adapter, "rate_limiter", None)
                else {}
            ),
        },
        "runtime": {
            "active_sessions": len(bot_instance.context_manager._windows) if bot_instance.context_manager else 0,
            "pending_replies": len(bot_instance._reply_tasks),
            "pending_api_calls": len(bot_instance.qq_adapter._pending_api) if bot_instance.qq_adapter else 0,
        },
        "llm": llm_health,
        "rich_media": rich_media,
        "recognition_history": recognition_history,
        "emotion": emotion,
    }


@app.get("/api/qq/members")
async def get_qq_members():
    """已知群成员（openid + 显示名）。

    官方通道拿不到 QQ 号，面板要 @ 某人时只能用 member_openid —— 这个
    列表就是给调用方挑 id 用的（NapCat 通道没有这个能力，返回空）。
    """
    if not bot_instance or not bot_instance.qq_adapter:
        return {"members": [], "supported": False}
    getter = getattr(bot_instance.qq_adapter, 'known_members', None)
    if getter is None:
        return {"members": [], "supported": False}
    try:
        members = getter()
    except Exception as e:
        logger.error("获取群成员列表失败：%s", e)
        return {"members": [], "supported": True, "error": str(e)}
    return {"members": members, "supported": True}


@app.get("/api/personality")
async def get_personality():
    if not bot_instance or not bot_instance.personality:
        # 返回默认人格配置
        return {
            "name": "爱丽丝",
            "nickname": "小艾",
            "age_range": "20-25",
            "avatar_description": "",
            "background": "一个活泼可爱、喜欢聊天的女孩",
            "traits": {
                "openness": 0.7,
                "conscientiousness": 0.5,
                "extraversion": 0.8,
                "agreeableness": 0.85,
                "neuroticism": 0.3
            },
            "interested_topics": ["美食", "旅行", "音乐", "电影", "闲聊"],
            "bored_topics": ["广告", "政治"],
            "humor_style": "dry",
            "taboo_topics": [],
            "description": ""
        }
    personality = bot_instance.personality.to_dict()
    personality["description"] = getattr(bot_instance.personality, 'description', '')
    return personality


@app.get("/api/sessions")
async def get_sessions():
    """会话列表 = 当前活跃(内存窗口) + 历史会话(SQLite记忆)。

    重启后内存窗口为空，靠历史记忆恢复会话管理，避免"什么都看不到"。
    """
    if not bot_instance:
        return {"sessions": []}

    seen = set()
    sessions = []

    def normalize(sid: str) -> str:
        # 同一群可能以 group_id 或完整 session 名出现在不同来源，统一成
        # 基础群号再比较，避免同一群被同时列为“活跃”和“历史”两项。
        return sid[len("group_"):] if sid.startswith("group_") else sid

    def add(sid: str, active: bool, **extra) -> None:
        key = normalize(sid)
        if not sid or key in seen:
            return
        seen.add(key)
        item = {"session": sid, "active": active}
        item.update(extra)
        sessions.append(item)

    # 1. 当前活跃窗口（内存），优先展示
    if bot_instance.context_manager:
        for sid in bot_instance.context_manager._windows.keys():
            add(sid, True)

    # 2. 历史会话（SQLite 记忆），重启后仍可恢复
    try:
        if bot_instance.memory_storage:
            for row in await bot_instance.memory_storage.list_sessions(limit=50):
                sid = row.get("session") or ""
                add(
                    sid,
                    False,
                    message_count=row.get("message_count", 0),
                    last_active=(row.get("last_active") or ""),
                )
    except Exception as e:
        logger.error(f"列出会话失败：{e}")

    return {"sessions": sessions}


@app.get("/api/context/{session_id}")
async def get_context(session_id: str, page: int = 1, page_size: int = 30):
    """会话消息（分页）。

    - page=1 且内存窗口有消息：返回窗口内的最近聊天记录；
      更早的历史由「加载更早」分页拉取（SQLite episodic，即消息）。
    - 重启后窗口为空：直接分页返回 SQLite 历史，避免什么都看不到。
    - 绝不一次把全部消息载入前端。
    """
    page = max(1, page)
    page_size = max(1, min(page_size, 100))
    empty = {"messages": [], "total": 0, "page": page, "page_size": page_size, "has_more": False}
    if not bot_instance or not bot_instance.memory_storage:
        return empty

    window_msgs = []
    if bot_instance.context_manager:
        window = bot_instance.context_manager.get_window(session_id)
        window_msgs = list(window.messages)  # 时间正序（旧→新）

    storage = bot_instance.memory_storage

    async def history_count(before=None):
        try:
            return await storage.count_session_messages(session_id, before=before)
        except Exception:
            return 0

    async def history_page(offset, limit, before=None):
        try:
            return await storage.get_session_messages(session_id, limit=limit, offset=offset, before=before)
        except Exception:
            return []

    # 内存窗口非空：窗口日志在前，历史记忆在后（以最早窗口消息时间为界，天然不重叠）
    if window_msgs:
        oldest_ts = window_msgs[0].timestamp
        db_total = await history_count(before=oldest_ts)
        total = len(window_msgs) + db_total

        if page == 1:
            msgs = [_window_msg_to_dict(m) for m in window_msgs]
            return {
                "messages": msgs,
                "total": total,
                "page": page,
                "page_size": page_size,
                "has_more": db_total > 0,
            }

        offset = (page - 2) * page_size  # page2 起从历史第一页开始
        rows = await history_page(offset, page_size, before=oldest_ts)
        rows = rows[::-1]  # 库内为倒序（新→旧），翻转为升序，前端前置后严格「旧在上、新在下」
        msgs = [_memory_to_msg_dict(m) for m in rows]
        return {
            "messages": msgs,
            "total": total,
            "page": page,
            "page_size": page_size,
            "has_more": (page - 1) * page_size < db_total,
        }

    # 窗口为空（如重启后）：直接读历史
    db_total = await history_count()
    offset = (page - 1) * page_size
    rows = await history_page(offset, page_size)
    rows = rows[::-1]  # 同上：库内倒序翻转为升序，前端按时间正序展示
    msgs = [_memory_to_msg_dict(m) for m in rows]
    return {
        "messages": msgs,
        "total": db_total,
        "page": page,
        "page_size": page_size,
        "has_more": page * page_size < db_total,
    }


def _window_msg_to_dict(m) -> dict:
    return {
        "sender": m.sender_name,
        "content": m.content,
        "is_bot": m.is_bot,
        "timestamp": m.timestamp.isoformat(),
        "from_history": False,
    }


def _memory_to_msg_dict(mem) -> dict:
    """episodic 记忆即一条消息：content 形如「昵称：内容」，metadata 保留发送者信息。

    bot 自己发出的消息 metadata 带 is_bot=True，据此渲染为 bot 发言侧。
    """
    content = mem.content or ""
    meta = mem.metadata or {}
    sender = meta.get("sender_name") or ""
    is_bot = bool(meta.get("is_bot"))
    body = content
    if sender and content.startswith(sender + "："):
        body = content[len(sender) + 1:]
    fallback = "爱丽丝" if is_bot else "历史记录"
    return {
        "sender": sender or fallback,
        "content": body or content,
        "is_bot": is_bot,
        "timestamp": mem.created_at.isoformat(),
        "from_history": True,
    }


@app.get("/api/memories")
async def get_memories(
    session: str = "",
    q: str = "",
    type: str = "all",
    page: int = 1,
    page_size: int = 30,
    limit: int = 0,
):
    """分页获取长期记忆（支持按会话/关键词/类型过滤）。

    ``limit`` 保留给旧版前端兼容；新版使用 ``page/page_size``。筛选、排序、
    总数统计都在 SQLite 层完成，避免每次打开页面都把整个记忆库读入内存。
    type: all=长期记忆+群聊纪要+表达习惯, memory=仅长期记忆,
    digest=仅群聊纪要, expressions=仅学到的表达习惯
    """
    page = max(1, int(page))
    if limit > 0:
        page_size = limit
    page_size = max(1, min(int(page_size), 100))
    empty = {
        "memories": [],
        "total": 0,
        "page": page,
        "page_size": page_size,
        "total_pages": 0,
        "has_more": False,
    }
    if not bot_instance or not bot_instance.memory_storage:
        return empty

    try:
        if type == "digest":
            allowed_types = {"session_summary"}
        elif type == "expressions":
            allowed_types = {"expression_pattern"}
        elif type == "memory":
            allowed_types = {"episodic", "semantic"}
        else:
            allowed_types = {
                "episodic", "semantic", "session_summary", "expression_pattern"
            }
        decay_presets = getattr(bot_instance, "memory_decay_presets", {}) or {}
        half_life_days = getattr(bot_instance, "memory_half_life_days", 30)
        memories, total = await bot_instance.memory_storage.get_memories_page(
            session=session,
            query=q,
            memory_types=sorted(allowed_types),
            limit=page_size,
            offset=(page - 1) * page_size,
            half_life_days=half_life_days,
            decay_presets=decay_presets,
        )
    except Exception as e:
        logger.error(f"加载记忆失败：{e}")
        return empty

    from datetime import datetime
    now = datetime.now()
    result = []
    for m in memories:
        decay_presets = getattr(bot_instance, "memory_decay_presets", {}) or {}
        half_life = decay_presets.get(m.memory_type, {}).get(
            "half_life_days", half_life_days
        )
        eff = bot_instance.memory_storage._storage._effective_importance(m, now, half_life)
        result.append({
            "id": m.id,
            "content": m.content,
            "importance": round(m.importance, 3),
            "effective_importance": round(eff, 3),
            "memory_type": m.memory_type,
            "tags": list(m.tags or []),
            "created_at": m.created_at.isoformat(),
            "last_accessed": m.last_accessed.isoformat(),
            "source_session": m.source_session,
            "sender_name": (m.metadata or {}).get("sender_name", ""),
            "evidence_count": int((m.metadata or {}).get("evidence_count", 0) or 0),
        })

    total_pages = (total + page_size - 1) // page_size if total else 0
    return {
        "memories": result,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "has_more": page < total_pages,
    }


@app.get("/api/profiles")
async def get_profiles(page: int = 1, page_size: int = 30, q: str = ""):
    """分页获取用户画像，避免画像数量增长后一次性渲染全部卡片。"""
    page = max(1, int(page))
    page_size = max(1, min(int(page_size), 100))
    q = (q or "").strip()[:80]
    empty = {
        "profiles": [],
        "total": 0,
        "page": page,
        "page_size": page_size,
        "q": q,
        "total_pages": 0,
        "has_more": False,
    }
    if not bot_instance or not bot_instance.memory_storage:
        return empty
    try:
        profiles, total = await bot_instance.memory_storage.get_profiles_page(
            limit=page_size, offset=(page - 1) * page_size, query=q
        )
        result = []
        for p in profiles:
            meta = p.metadata or {}
            result.append({
                "id": p.id,
                "sender_id": meta.get("sender_id", ""),
                "sender_name": meta.get("sender_name", "") or "未知用户",
                "content": p.content,
                "fact_count": meta.get("fact_count", 0),
                "daily_count": meta.get("daily_count", 0),
                # 提炼素材原句：用于在页面上核对"哪句话导致了这个结论"
                "source_facts": meta.get("source_facts", []) or [],
                "source_daily": meta.get("source_daily", []) or [],
                "warnings": meta.get("warnings", []) or [],
                # 画像是历次结论迭代出来的，展示累积轨迹而不是单次快照
                "first_distilled_at": meta.get("first_distilled_at", "") or p.created_at.isoformat(),
                "last_distilled_at": meta.get("last_distilled_at", "") or p.created_at.isoformat(),
                "distill_count": meta.get("distill_count", 0) or 0,
                "previous_summary": meta.get("previous_summary", "") or "",
                "mbti": meta.get("mbti") or None,
                "created_at": p.created_at.isoformat(),
                # 注意：last_accessed 是"最近被检索召回"的时间（记忆保鲜会刷新它），
                # 不代表重新提炼过，前端不要再标成"更新"
                "last_accessed": p.last_accessed.isoformat(),
                "source_session": p.source_session,
            })
        total_pages = (total + page_size - 1) // page_size if total else 0
        return {
            "profiles": result,
            "total": total,
            "page": page,
            "page_size": page_size,
            "q": q,
            "total_pages": total_pages,
            "has_more": page < total_pages,
        }
    except Exception as e:
        logger.error(f"加载用户画像失败：{e}")
        return empty


@app.post("/api/profiles/distill")
async def distill_profiles():
    """手动触发一次用户画像提炼（force=True）"""
    if not bot_instance:
        return {"success": False, "error": "Bot not initialized"}
    try:
        result = await bot_instance._distill_user_profiles(force=True)
        return {"success": True, **result}
    except Exception as e:
        logger.error(f"手动提炼用户画像失败：{e}")
        return {"success": False, "error": str(e)}


IDENTITY_DB = BASE_DIR / "data" / "memory.db"
IDENTITY_MAP = BASE_DIR / "data" / "person_id_map.json"


def _identity_conn(readonly: bool = True) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{IDENTITY_DB}?mode=ro", uri=True, timeout=5)
    else:
        conn = sqlite3.connect(str(IDENTITY_DB), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


@app.get("/api/identity/pending")
async def identity_pending():
    """列出还没对上 openid 的老画像，以及昵称能匹配到的候选。"""
    from core.identity import load_mapping, pending_candidates

    def work():
        mapping = load_mapping(IDENTITY_MAP)
        if not IDENTITY_DB.exists():
            return {"mapping": mapping, "pending": [], "error": "数据库不存在"}
        conn = _identity_conn()
        try:
            return {"mapping": mapping, "pending": pending_candidates(conn, mapping)}
        finally:
            conn.close()

    return await asyncio.to_thread(work)


@app.post("/api/identity/bind")
async def identity_bind(request: Request):
    """把一个人的历史记忆从 QQ 号改写成 openid。"""
    from core.identity import bind_one

    data = await request.json()
    qq = str(data.get("qq") or "").strip()
    openid = str(data.get("openid") or "").strip()

    def work():
        conn = _identity_conn(readonly=False)
        try:
            return bind_one(conn, IDENTITY_MAP, qq, openid)
        finally:
            conn.close()

    try:
        result = await asyncio.to_thread(work)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"身份绑定失败：{exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    logger.info(f"身份已绑定：QQ {qq} -> {openid}，改写 {result['updated_memories']} 条记忆")
    return {"success": True, **result}


IDENTITY_PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>爱丽丝 · 身份对齐</title>
<style>
:root{--bg:#f6f5fb;--card:#fff;--text:#1c1931;--sub:#5c5879;--muted:#9490ad;
--border:rgba(28,25,49,.09);--primary:#7c6cff;--rose:#ec4899;--ok:#10b981;--warn:#f59e0b;
--grad:linear-gradient(115deg,#7c6cff 0%,#c256e0 38%,#f06ba5 66%,#fbbf6c 100%);
--radius:18px;--mono:'JetBrains Mono',ui-monospace,Menlo,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;padding:28px 20px 60px;background:var(--bg);color:var(--text);
font:15px/1.6 -apple-system,'Segoe UI','Noto Sans SC',sans-serif}
.wrap{max-width:920px;margin:0 auto}
h1{font-size:24px;margin:0 0 6px;background:var(--grad);-webkit-background-clip:text;
background-clip:text;color:transparent;display:inline-block}
.lead{color:var(--sub);margin:0 0 22px;font-size:14px}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
padding:18px 20px;margin-bottom:16px;box-shadow:0 6px 24px -18px rgba(28,25,49,.4)}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.person{padding:14px 0;border-bottom:1px solid var(--border)}
.person:last-child{border-bottom:0}
.name{font-weight:600}
.qq{font-family:var(--mono);font-size:12px;color:var(--muted)}
.meta{font-size:12.5px;color:var(--sub);margin-top:3px}
.tag{font-size:11.5px;padding:2px 9px;border-radius:99px;background:rgba(124,108,255,.1);
color:#5b4bff;font-weight:600}
.tag.ok{background:rgba(16,185,129,.12);color:#0b7a5b}
.tag.warn{background:rgba(245,158,11,.14);color:#9a6408}
button{border:0;border-radius:10px;padding:7px 14px;font-size:13px;font-weight:600;
cursor:pointer;background:var(--primary);color:#fff}
button:hover{filter:brightness(1.06)}
button.ghost{background:rgba(124,108,255,.1);color:#5b4bff}
button:disabled{opacity:.45;cursor:default}
input{border:1px solid var(--border);border-radius:10px;padding:8px 12px;font-size:13.5px;
font-family:var(--mono);min-width:250px;background:#fbfaff}
.empty{color:var(--muted);font-size:14px;padding:10px 0}
code{font-family:var(--mono);font-size:12px;background:rgba(124,108,255,.08);
padding:1px 6px;border-radius:6px}
#toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%) translateY(20px);
background:#1c1931;color:#fff;padding:11px 20px;border-radius:12px;font-size:13.5px;
opacity:0;transition:.25s;pointer-events:none}
#toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
</style></head><body><div class="wrap">
<h1>身份对齐</h1>
<p class="lead">官方通道用 openid，NapCat 时代用 QQ 号。绑定后，这个人的历史画像和聊天素材会接到新身份上，爱丽丝不会再把他当新人。</p>

<div class="card">
  <div class="row" style="justify-content:space-between">
    <strong>待认领</strong>
    <button class="ghost" onclick="load()">刷新</button>
  </div>
  <div id="pending"><div class="empty">加载中…</div></div>
</div>

<div class="card">
  <strong>手动绑定</strong>
  <p class="meta">知道 openid 时直接填。openid 是 32 位十六进制，可从群消息日志里取。</p>
  <div class="row" style="margin-top:10px">
    <input id="qq" placeholder="QQ 号，如 123456789" style="min-width:170px">
    <input id="openid" placeholder="openid，32 位十六进制">
    <button onclick="manualBind()">绑定</button>
  </div>
</div>

<div class="card">
  <strong>已绑定</strong>
  <div id="bound" class="meta">加载中…</div>
</div>
</div>
<div id="toast"></div>
<script>
function toast(msg){const t=document.getElementById('toast');t.textContent=msg;
t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2600);}
function esc(s){return String(s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function load(){
  try{
    const r=await fetch('/api/identity/pending');const d=await r.json();
    renderPending(d.pending||[]);renderBound(d.mapping||{});
  }catch(e){document.getElementById('pending').innerHTML='<div class="empty">加载失败：'+esc(e.message)+'</div>';}
}
function renderPending(list){
  const box=document.getElementById('pending');
  if(!list.length){box.innerHTML='<div class="empty">全部对上了，没有待认领的人。</div>';return;}
  box.innerHTML=list.map(p=>{
    const names=p.names.map(esc).join(' / ');
    const cands=(p.candidates||[]).map(c=>
      `<button class="ghost" onclick="bind('${p.qq}','${c.openid}')">认领 → ${esc(c.name)}（${c.messages} 条）</button>`
    ).join(' ');
    const tag=p.confidence==='high'?'<span class="tag ok">可自动匹配</span>'
      :(p.confidence==='low'?'<span class="tag warn">多个同名</span>':'<span class="tag">新通道未发言</span>');
    return `<div class="person"><div class="row" style="justify-content:space-between">
      <div><span class="name">${names||'未知'}</span> <span class="qq">${p.qq}</span> ${tag}
      <div class="meta">素材 ${p.fact_count} 条 · 最近 ${esc((p.last_active||'').slice(0,16))} · 群 ${p.sessions.map(s=>esc(s)).join('、')||'-'}</div></div>
      <div>${cands||''}</div></div></div>`;
  }).join('');
}
function renderBound(mapping){
  const keys=Object.keys(mapping||{});
  const box=document.getElementById('bound');
  if(!keys.length){box.textContent='暂无';return;}
  box.innerHTML=keys.map(k=>`<div style="font-family:var(--mono);font-size:12.5px;padding:3px 0">
    ${esc(k)} → ${esc(mapping[k])}</div>`).join('');
}
async function bind(qq,openid){
  if(!confirm('确认这个 QQ 号就是该 openid 本人？\\n绑定后他的历史记忆会迁到新身份。')) return;
  await post({qq,openid});
}
async function manualBind(){
  const qq=document.getElementById('qq').value.trim();
  const openid=document.getElementById('openid').value.trim();
  if(!qq||!openid){toast('两个都要填');return;}
  await post({qq,openid});
}
async function post(payload){
  try{
    const r=await fetch('/api/identity/bind',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)});
    const d=await r.json();
    if(!r.ok) throw new Error(d.detail||'绑定失败');
    toast(`已绑定，改写 ${d.updated_memories} 条记忆，合并 ${d.merged_profiles} 组画像`);
    document.getElementById('qq').value='';document.getElementById('openid').value='';
    load();
  }catch(e){toast(e.message);}
}
load();
</script></body></html>"""


@app.get("/identity")
async def identity_page():
    return HTMLResponse(content=IDENTITY_PAGE)


@app.get("/api/token-usage")
async def get_token_usage(days: int = 7):
    """LLM token 消耗统计：按天、按功能点拆开。"""
    if not bot_instance:
        return {"days": [], "sites": [], "totals": {}, "enabled": False}
    collector = getattr(bot_instance, "token_usage", None)
    if collector is None or not collector.enabled:
        return {"days": [], "sites": [], "totals": {}, "enabled": False}
    try:
        keep_days = max(1, min(int(days or 7), 30))
        # 先把内存里还没落库的用量刷进去，面板看到的才是完整的。
        await collector.flush()
        rows = await bot_instance.memory_storage.get_llm_token_usage(keep_days)
    except Exception as e:
        logger.error(f"加载 token 用量统计失败：{e}")
        return {"days": [], "sites": [], "totals": {}, "enabled": True, "error": str(e)}

    day_totals: dict[str, dict] = {}
    site_totals: dict[str, dict] = {}
    grand = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for row in rows:
        day = str(row.get("day") or "")
        site = str(row.get("site") or "default")
        model = str(row.get("model") or "")
        calls = int(row.get("calls") or 0)
        prompt = int(row.get("prompt_tokens") or 0)
        completion = int(row.get("completion_tokens") or 0)
        total = int(row.get("total_tokens") or 0)

        day_row = day_totals.setdefault(
            day,
            {"day": day, "calls": 0, "prompt_tokens": 0,
             "completion_tokens": 0, "total_tokens": 0},
        )
        site_row = site_totals.setdefault(
            site,
            {"site": site, "label": site_label(site), "calls": 0, "prompt_tokens": 0,
             "completion_tokens": 0, "total_tokens": 0, "models": {}},
        )
        model_row = site_row["models"].setdefault(
            model or "未知模型",
            {"model": model or "未知模型", "calls": 0, "total_tokens": 0},
        )
        for target in (day_row, site_row):
            target["calls"] += calls
            target["prompt_tokens"] += prompt
            target["completion_tokens"] += completion
            target["total_tokens"] += total
        model_row["calls"] += calls
        model_row["total_tokens"] += total
        grand["calls"] += calls
        grand["prompt_tokens"] += prompt
        grand["completion_tokens"] += completion
        grand["total_tokens"] += total

    days_list = sorted(day_totals.values(), key=lambda item: item["day"], reverse=True)
    sites_list = sorted(
        site_totals.values(), key=lambda item: item["total_tokens"], reverse=True
    )
    return {
        "days": days_list,
        "sites": sites_list,
        "totals": grand,
        "enabled": True,
        "retention_days": collector.retention_days,
    }


@app.get("/api/group-analysis/reports")
async def get_group_analysis_reports(session: str = "", limit: int = 30):
    """读取群聊日报历史；原始群消息不直接暴露给面板。"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"reports": [], "total": 0}
    try:
        rows = await bot_instance.memory_storage.get_group_analysis_reports(
            session=(session or "").strip(),
            limit=max(1, min(int(limit), 100)),
        )
        reports = []
        for row in rows:
            meta = row.metadata or {}
            reports.append({
                "id": row.id,
                "session": row.source_session,
                "content": row.content,
                "report_date": meta.get("report_date", ""),
                "days": meta.get("days", 1),
                "message_count": meta.get("message_count", 0),
                "participant_count": meta.get("participant_count", 0),
                "analysis_error": meta.get("analysis_error", ""),
                "created_at": row.created_at.isoformat(),
            })
        return {"reports": reports, "total": len(reports)}
    except Exception as e:
        logger.error(f"加载群聊日报失败：{e}")
        return {"reports": [], "total": 0, "error": str(e)}


@app.get("/api/group-analysis/sessions")
async def get_group_analysis_sessions():
    """读取有日报原始素材的群，和普通会话列表保持隔离。"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"sessions": []}
    try:
        rows = await bot_instance.memory_storage.get_group_analysis_sessions()
        return {"sessions": rows}
    except Exception as e:
        logger.error(f"加载群聊日报会话失败：{e}")
        return {"sessions": [], "error": str(e)}


@app.post("/api/group-analysis/run")
async def run_group_analysis(request: Request):
    """从管理面板手动启动指定群的日报；群内文本不会触发此任务。

    body 可选 `report_date`("YYYY-MM-DD")：重新分析并补发指定自然日的日报。
    """
    if not bot_instance:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        if not isinstance(data, dict):
            data = {}
        session = str(data.get("session") or "").strip()
        report_date = str(data.get("report_date") or "").strip()
        return await bot_instance.trigger_group_analysis(session, report_date=report_date)
    except Exception as e:
        logger.error(f"手动生成群聊日报失败：{e}")
        return {"success": False, "error": str(e)}


def _get_meme_manager():
    return getattr(bot_instance, "meme_manager", None) if bot_instance else None


@app.get("/api/memes")
async def get_memes(
    category: str = "",
    q: str = "",
    page: int = 1,
    page_size: int = 48,
):
    """分页读取本地表情库元数据。"""
    manager = _get_meme_manager()
    if not manager:
        return {"memes": [], "total": 0, "page": page, "page_size": page_size, "total_pages": 0}
    try:
        # 先同步磁盘最新清单，避免自动收集的新素材在运行内存里不可见。
        await asyncio.to_thread(manager.reload)
        items, total = await asyncio.to_thread(
            manager.list_memes,
            category=category,
            query=q,
            page=page,
            page_size=page_size,
        )
        page = max(1, int(page))
        page_size = max(1, min(100, int(page_size)))
        for item in items:
            item["image_url"] = f"/api/memes/image/{item.get('id', '')}"
        total_pages = (total + page_size - 1) // page_size if total else 0
        return {
            "memes": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "has_more": page < total_pages,
        }
    except Exception as exc:
        logger.error("加载表情失败：%s", exc)
        return {"memes": [], "total": 0, "page": page, "page_size": page_size, "total_pages": 0, "error": str(exc)}


@app.get("/api/memes/categories")
async def get_meme_categories():
    manager = _get_meme_manager()
    if not manager:
        return {"categories": [], "stats": {}}
    try:
        return {
            "categories": await asyncio.to_thread(manager.categories),
            "stats": await asyncio.to_thread(manager.stats),
        }
    except Exception as exc:
        logger.error("加载表情分类失败：%s", exc)
        return {"categories": [], "stats": {}, "error": str(exc)}


@app.get("/api/memes/image/{meme_id}")
async def get_meme_image(meme_id: str):
    manager = _get_meme_manager()
    if not manager:
        raise HTTPException(status_code=404, detail="表情库未初始化")
    result = await asyncio.to_thread(manager.get_bytes, meme_id)
    if not result:
        raise HTTPException(status_code=404, detail="表情不存在")
    item, content = result
    media_types = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "GIF": "image/gif",
        "WEBP": "image/webp",
    }
    return Response(content=content, media_type=media_types.get(item.get("format"), "application/octet-stream"))


@app.post("/api/memes/upload")
async def upload_meme(request: Request):
    manager = _get_meme_manager()
    if not manager:
        return {"success": False, "error": "表情库未初始化"}
    try:
        data = await request.json()
        if not isinstance(data, dict):
            return {"success": False, "error": "请求格式不正确"}
        item = await asyncio.to_thread(
            manager.add_data_url,
            data.get("data_url", ""),
            category=data.get("category", "待整理"),
            meaning=data.get("meaning", data.get("description", "")),
            tags=data.get("tags", []),
        )
        item["image_url"] = f"/api/memes/image/{item.get('id', '')}"
        return {"success": True, "item": item}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.post("/api/memes/category")
async def create_meme_category(request: Request):
    manager = _get_meme_manager()
    if not manager:
        return {"success": False, "error": "表情库未初始化"}
    try:
        data = await request.json()
        item = await asyncio.to_thread(
            manager.create_category,
            (data or {}).get("name", ""),
            (data or {}).get("description", ""),
        )
        return {"success": True, "category": item}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.post("/api/memes/send")
async def send_meme(request: Request):
    if not bot_instance:
        return {"success": False, "error": "Bot 未初始化"}
    try:
        data = await request.json()
        data = data if isinstance(data, dict) else {}
        return await bot_instance.send_meme(
            str(data.get("session") or ""),
            meme_id=str(data.get("meme_id") or ""),
            category=str(data.get("category") or ""),
        )
    except Exception as exc:
        logger.error("手动发送表情失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.post("/api/send/reply")
async def send_reply(request: Request):
    """以机器人的身份补发一条群回复（走真实生成链路）。

    用途：机器人在某条消息上没能给出回复（例如上游工具冲突导致整轮沉默），
    事后从面板补一条。此时不重放入站事件——那条消息早已过期，走了会撞
    陈旧积压过滤——而是直接用群里那一轮的输入重新生成，保留该群的人格、
    说话风格、记忆检索和联网能力，再按引用回复发出去。

    参数：group_id（群 openid）、message（群友原话）、reply_to_id（可选，
    引用回复的消息 id）、direction（to_bot / group）、context（可选，上下文说明）。
    """
    if not bot_instance:
        return {"success": False, "error": "Bot 未初始化"}
    try:
        data = await request.json()
        data = data if isinstance(data, dict) else {}
        group_id = str(data.get("group_id") or "").strip()
        message = str(data.get("message") or "").strip()
        if not group_id or not message:
            return {"success": False, "error": "group_id 和 message 必填"}

        session_id = f"group_{group_id}"
        direction = str(data.get("direction") or "to_bot").strip()
        reply_to_id = str(data.get("reply_to_id") or "").strip() or None
        context_prompt = str(data.get("context") or "").strip() or (
            "[刚刚] 群友(对你说)：" + message
        )

        gen_result = await bot_instance.reply_generator.generate(
            context_prompt=context_prompt,
            current_message=message,
            emotional_state=(
                bot_instance.emotional_manager.get_state(session_id)
                if getattr(bot_instance, "emotional_manager", None)
                and bot_instance.emotional_manager.enabled
                else None
            ),
            direction=direction,
            session_id=session_id,
            persona_prompt=bot_instance._persona_prompt_for(group_id),
            speaking_style=bot_instance._speaking_style_for(group_id),
        )
        if not gen_result:
            return {"success": False, "error": "生成器选择沉默，未发送"}
        reply_text = str(gen_result.get("reply") or "").strip()
        if not reply_text:
            return {"success": False, "error": "生成内容为空，未发送"}

        ok, message_id = await bot_instance.qq_adapter.send_message_with_id(
            session_id, reply_text, reply_to_id=reply_to_id
        )
        return {
            "success": bool(ok),
            "reply": reply_text,
            "message_id": message_id,
            "error": "" if ok else "发送失败",
        }
    except Exception as exc:
        logger.error("手动补发回复失败：%s", exc, exc_info=True)
        return {"success": False, "error": str(exc)}


# 面板发图只能读取白名单目录下的文件，避免面板变成任意文件读取接口。
SEND_MEDIA_DIR = Path(os.environ.get("ALICE_SEND_MEDIA_DIR", "/app/data/outbox"))
MAX_SEND_IMAGE_BYTES = 32 * 1024 * 1024


def _resolve_send_media_path(raw: str) -> Path:
    """把面板传入的路径解析到白名单目录内；越界或非法路径直接报错。"""
    base = SEND_MEDIA_DIR.resolve()
    relative = str(raw or "").strip().lstrip("/")
    if not relative:
        raise ValueError("图片路径为空")
    candidate = (base / relative).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"路径超出允许的发送目录：{raw}")
    if not candidate.is_file():
        raise ValueError(f"文件不存在：{raw}")
    if candidate.stat().st_size > MAX_SEND_IMAGE_BYTES:
        raise ValueError(f"文件过大：{raw}")
    return candidate


@app.post("/api/send/images")
async def send_images(request: Request):
    """按原图发送多张图片到指定会话。

    body: {"session": "private_1021803090", "paths": ["02.jpeg"],
           "mode": "chunks|forward", "text": "", "per_message": 9,
           "at": ["2335864693"]}
    """
    if not bot_instance:
        return {"success": False, "error": "Bot 未初始化"}
    try:
        data = await request.json()
        data = data if isinstance(data, dict) else {}
        session_id = str(data.get("session") or "").strip()
        if not session_id.startswith(("group_", "private_")):
            return {"success": False, "error": "会话格式不正确"}
        raw_paths = data.get("paths")
        if not isinstance(raw_paths, list):
            raw_paths = []
        paths = [str(item) for item in raw_paths if str(item).strip()]
        if not paths:
            return {"success": False, "error": "没有指定图片"}
        text = str(data.get("text") or "")
        raw_at = data.get("at")
        if not isinstance(raw_at, list):
            raw_at = []
        at_users = [str(item).strip() for item in raw_at if str(item).strip()]
        mode = str(data.get("mode") or "chunks")
        try:
            per_message = int(data.get("per_message") or 9)
        except (TypeError, ValueError):
            per_message = 9
        payloads: list[bytes] = []
        for raw in paths:
            try:
                resolved = _resolve_send_media_path(raw)
            except ValueError as exc:
                return {"success": False, "error": str(exc)}
            payloads.append(await asyncio.to_thread(resolved.read_bytes))
        return await bot_instance.send_images(
            session_id,
            payloads,
            text=text,
            at_users=at_users,
            mode=mode,
            per_message=per_message,
        )
    except Exception as exc:
        logger.error("面板发图失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.post("/api/send/card")
async def send_card(request: Request):
    """手动发一条官方图文卡片（msg_type=8）。

    body: {"session": "group_xxx", "title": "标题", "description": "描述",
           "url": "https://...", "pic_url": "https://...", "image": "01.png"}

    给了 ``image`` 就先传进素材库拿一个 https 图片地址（卡片的图片地址必须是
    https，官方富媒体接口只给 file_info、不给公网链接）；没给就得自己提供
    ``url`` + ``pic_url``。
    """
    if not bot_instance:
        return {"success": False, "error": "Bot 未初始化"}
    try:
        data = await request.json()
        data = data if isinstance(data, dict) else {}
        session_id = str(data.get("session") or "").strip()
        if not session_id.startswith(("group_", "private_")):
            return {"success": False, "error": "会话格式不正确"}
        title = str(data.get("title") or "").strip()
        description = str(data.get("description") or "").strip()
        url = str(data.get("url") or "").strip()
        pic_url = str(data.get("pic_url") or "").strip()
        image = str(data.get("image") or "").strip()
        adapter = bot_instance.qq_adapter
        send_card = getattr(adapter, "send_card_with_id", None)
        if not callable(send_card):
            return {"success": False, "error": "当前通道不支持图文卡片"}
        if image:
            upload_media = getattr(adapter, "upload_media_image", None)
            if not callable(upload_media):
                return {"success": False, "error": "当前通道不支持素材库"}
            try:
                resolved = _resolve_send_media_path(image)
            except ValueError as exc:
                return {"success": False, "error": str(exc)}
            payload = await asyncio.to_thread(resolved.read_bytes)
            media = await upload_media(
                payload, filename="", purpose=f"manual_card:{session_id}"
            )
            media_url = str(media.get("preview_url") or "")
            url = url or media_url
            pic_url = pic_url or media_url
        if not url or not pic_url:
            return {"success": False, "error": "需要 url + pic_url，或者给一张图片"}
        ok, message_id = await send_card(
            session_id,
            title=title,
            description=description,
            url=url,
            pic_url=pic_url,
        )
        return {
            "success": bool(ok),
            "message_id": message_id,
            "error": "" if ok else "发送失败",
        }
    except Exception as exc:
        logger.error("面板发图文卡片失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.post("/api/memes/{meme_id}")
async def update_meme(meme_id: str, request: Request):
    manager = _get_meme_manager()
    if not manager:
        return {"success": False, "error": "表情库未初始化"}
    try:
        data = await request.json()
        item = await asyncio.to_thread(
            manager.update,
            meme_id,
            category=(data or {}).get("category"),
            meaning=(data or {}).get("meaning", (data or {}).get("description")),
            tags=(data or {}).get("tags"),
        )
        if not item:
            return {"success": False, "error": "表情不存在"}
        item["image_url"] = f"/api/memes/image/{item.get('id', '')}"
        return {"success": True, "item": item}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.delete("/api/memes/{meme_id}")
async def delete_meme(meme_id: str):
    manager = _get_meme_manager()
    if not manager:
        return {"success": False, "error": "表情库未初始化"}
    try:
        deleted = await asyncio.to_thread(manager.delete, meme_id)
        return {"success": deleted, "error": "表情不存在" if not deleted else ""}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.get("/api/slang")
async def get_slang():
    """群聊黑话词表（Web 管理用，返回全部含停用项）"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"slang": [], "total": 0, "cleanup": {}}
    try:
        rows = await bot_instance.memory_storage.list_slang()
        slang_config = getattr(bot_instance, "_slang_config", {}) or {}
        return {
            "slang": rows,
            "total": len(rows),
            "cleanup": slang_config.get("cleanup", {}) or {},
        }
    except Exception as e:
        logger.error(f"加载黑话失败：{e}")
        return {"slang": [], "total": 0, "cleanup": {}}


@app.post("/api/slang")
async def create_slang(request: Request):
    """手动新增一条黑话（source=manual，不会被自动提取覆盖）"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        term = (data.get("term") or "").strip()
        meaning = (data.get("meaning") or "").strip()
        if not term or not meaning:
            return {"success": False, "error": "词和含义都不能为空"}
        slang_id = await bot_instance.memory_storage.upsert_slang(
            term=term,
            meaning=meaning,
            session=(data.get("session") or "").strip(),
            example=(data.get("example") or "").strip(),
            source="manual",
            match_mode=data.get("match_mode", "auto"),
        )
        return {"success": bool(slang_id), "id": slang_id}
    except Exception as e:
        logger.error(f"创建黑话失败：{e}")
        return {"success": False, "error": str(e)}


@app.put("/api/slang/{slang_id}")
async def edit_slang(slang_id: int, request: Request):
    """修改黑话（含启用/停用）"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        ok = await bot_instance.memory_storage.update_slang(
            slang_id,
            term=data.get("term"),
            meaning=data.get("meaning"),
            example=data.get("example"),
            enabled=data.get("enabled"),
            match_mode=data.get("match_mode"),
        )
        return {"success": ok}
    except Exception as e:
        logger.error(f"更新黑话失败：{e}")
        return {"success": False, "error": str(e)}


@app.delete("/api/slang/{slang_id}")
async def remove_slang(slang_id: int):
    """删除一条黑话"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        ok = await bot_instance.memory_storage.delete_slang(slang_id)
        return {"success": ok, "message": "已删除" if ok else "词条不存在"}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/person-aliases")
async def get_person_aliases():
    """全局 QQ 称呼映射，后台管理用。"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"aliases": [], "total": 0}
    try:
        rows = await bot_instance.memory_storage.list_person_aliases()
        return {"aliases": rows, "total": len(rows)}
    except Exception as exc:
        logger.error("加载 QQ 称呼映射失败：%s", exc)
        return {"aliases": [], "total": 0, "error": str(exc)}


@app.post("/api/person-aliases")
async def create_person_alias(request: Request):
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        alias_id = await bot_instance.memory_storage.upsert_person_alias(
            alias=data.get("alias", ""),
            qq_id=data.get("qq_id", ""),
            description=data.get("description", ""),
            source="manual",
        )
        return {"success": bool(alias_id), "id": alias_id}
    except Exception as exc:
        logger.error("新增 QQ 称呼映射失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.put("/api/person-aliases/{alias_id}")
async def edit_person_alias(alias_id: int, request: Request):
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        ok = await bot_instance.memory_storage.update_person_alias(
            alias_id,
            alias=data.get("alias"),
            qq_id=data.get("qq_id"),
            description=data.get("description"),
            enabled=data.get("enabled"),
        )
        return {"success": ok}
    except Exception as exc:
        logger.error("更新 QQ 称呼映射失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.get("/api/knowledge")
async def get_knowledge():
    """全局热梗/游戏资料库，不按群隔离。"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"knowledge": [], "total": 0}
    try:
        rows = await bot_instance.memory_storage.list_knowledge()
        return {"knowledge": rows, "total": len(rows)}
    except Exception as exc:
        logger.error("加载资料库失败：%s", exc)
        return {"knowledge": [], "total": 0, "error": str(exc)}


@app.post("/api/knowledge")
async def create_knowledge(request: Request):
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        entry_id = await bot_instance.memory_storage.upsert_knowledge(
            name=data.get("name", ""),
            summary=data.get("summary", ""),
            aliases=data.get("aliases"),
            subject=data.get("subject", ""),
            source=data.get("source", ""),
            version=data.get("version", ""),
        )
        if not entry_id:
            return {"success": False, "error": "名称和解释都不能为空"}
        return {"success": True, "id": entry_id}
    except Exception as exc:
        logger.error("新增资料失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.put("/api/knowledge/{entry_id}")
async def edit_knowledge(entry_id: int, request: Request):
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        data = await request.json()
        ok = await bot_instance.memory_storage.update_knowledge(
            entry_id,
            name=data.get("name"),
            summary=data.get("summary"),
            aliases=data.get("aliases"),
            subject=data.get("subject"),
            source=data.get("source"),
            version=data.get("version"),
            enabled=data.get("enabled"),
        )
        return {"success": ok}
    except Exception as exc:
        logger.error("更新资料失败：%s", exc)
        return {"success": False, "error": str(exc)}


@app.delete("/api/knowledge/{entry_id}")
async def remove_knowledge(entry_id: int):
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        ok = await bot_instance.memory_storage.delete_knowledge(entry_id)
        return {"success": ok, "message": "已删除" if ok else "资料不存在"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.delete("/api/person-aliases/{alias_id}")
async def remove_person_alias(alias_id: int):
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    try:
        ok = await bot_instance.memory_storage.delete_person_alias(alias_id)
        return {"success": ok, "message": "已删除" if ok else "映射不存在"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.post("/api/slang/extract")
async def extract_slang_now():
    """立即从最近聊天记录提取黑话"""
    if not bot_instance:
        return {"success": False, "error": "Bot not initialized"}
    try:
        hours = int(bot_instance._slang_config.get("lookback_hours", 48))
        result = await bot_instance.extract_slang_all(hours=hours)
        return {"success": True, **result}
    except Exception as e:
        logger.error(f"手动提取黑话失败：{e}")
        return {"success": False, "error": str(e)}


@app.post("/api/expression-patterns/extract")
async def extract_expression_patterns_now():
    """立即从近期群聊提取可复用的情境表达习惯。"""
    if not bot_instance:
        return {"success": False, "error": "Bot not initialized"}
    try:
        config = getattr(bot_instance, "_expression_learning_config", {}) or {}
        result = await bot_instance.extract_expressions_all(
            hours=int(config.get("lookback_hours", 48))
        )
        return {"success": not result["errors"], **result}
    except Exception as e:
        logger.error("手动提取表达习惯失败：%s", e, exc_info=True)
        return {"success": False, "error": str(e)}


@app.post("/api/slang/cleanup")
async def cleanup_slang_now():
    """立即审核并清理明显错误的自动黑话（人工词条不会删除）。"""
    if not bot_instance:
        return {"success": False, "error": "Bot not initialized"}
    try:
        cleanup_cfg = (getattr(bot_instance, "_slang_config", {}) or {}).get("cleanup", {}) or {}
        result = await bot_instance.cleanup_slang_all(
            hours=int(cleanup_cfg.get("lookback_hours", 168))
        )
        return {"success": not result["error"], **result}
    except Exception as e:
        logger.error(f"手动清理黑话失败：{e}")
        return {"success": False, "error": str(e)}


@app.delete("/api/memories/{memory_id}")
async def delete_memory(memory_id: int):
    """删除一条长期记忆"""
    if not bot_instance or not bot_instance.memory_storage:
        return {"success": False, "error": "Bot not initialized"}
    # 用户画像提炼可能跨多个 await；删除若在其中间插入，提炼结果会把刚删掉的
    # 画像重新写回来。与提炼共用同一把锁，普通记忆删除也顺便保持数据库操作顺序。
    profile_guard = getattr(bot_instance, "_profile_distill_guard", None)
    guard_acquired = False
    try:
        if profile_guard is not None:
            while not profile_guard.acquire(blocking=False):
                await asyncio.sleep(0.05)
            guard_acquired = True
        ok = await bot_instance.memory_storage.delete(memory_id)
        return {"success": ok, "message": "已删除" if ok else "记忆不存在"}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if guard_acquired:
            profile_guard.release()


@app.post("/api/embedding/test")
async def test_embedding(request: Request):
    """测试嵌入模型连接"""
    try:
        data = await request.json()
        api_key = (data.get("api_key") or "").strip()
        if api_key.startswith('*'):
            api_key = str(
                load_config().get("memory", {}).get("embedding", {}).get("api_key", "")
            ).strip()
        if not api_key:
            return {"success": False, "error": "API Key 不能为空"}
        model = data.get("embed_model") or "Qwen/Qwen3-Embedding-8B"

        from modules.memory.embedding import EmbeddingRerankService
        svc = EmbeddingRerankService({
            "api_key": api_key,
            "base_url": data.get("base_url") or "https://api.siliconflow.cn/v1",
            "embed_model": model,
            "rerank_model": data.get("rerank_model") or "Qwen/Qwen3-Reranker-8B",
            "input_type": data.get("input_type") or None,
            "batch_size": data.get("batch_size") or 32,
        })
        try:
            vecs = await svc.embed(["测试连接"])
            if not vecs:
                return {"success": False, "error": "嵌入服务无返回"}
            dim = len(vecs[0])
            return {"success": True, "model": model, "dim": dim,
                    "message": f"连接成功，向量维度 {dim}"}
        finally:
            await svc.close()
    except Exception as e:
        return {"success": False, "error": f"{type(e).__name__}: {str(e)}"}


@app.get("/api/emotion/{session_id}")
async def get_emotion(session_id: str):
    if not bot_instance:
        return {"energy": 0.8, "engagement": 0.6, "mood": 0.5, "emotion": "平静"}
    if not bot_instance.emotional_manager.enabled:
        return {"energy": 0.7, "engagement": 0.5, "mood": 0.5, "emotion": "neutral"}
    return bot_instance.emotional_manager.get_state(session_id).to_dict()


@app.get("/api/providers")
async def get_providers():
    """获取所有 LLM providers"""
    config = load_config()
    providers = []
    for name, provider in normalize_llm_config(config).items():
        if isinstance(provider, dict):
            provider = normalize_minimax_provider(provider)
            providers.append({
                "name": name,
                "base_url": provider.get('base_url', ''),
                "model": provider.get('model', ''),
                "enabled": provider.get('enabled', True),
                "provider_type": provider.get('provider_type', 'openai_compatible'),
                "has_key": bool(provider.get('api_key')),
            })
    return {"providers": providers}


@app.post("/api/providers")
async def add_provider(request: Request):
    """添加新的 LLM provider"""
    try:
        data = await request.json()
        name = data.get('name', '').strip()
        if not name:
            return {"success": False, "error": "Provider name is required"}
        if not name.replace('_', '').replace('-', '').isalnum():
            return {"success": False, "error": "Invalid provider name"}

        current = load_config()
        llm = normalize_llm_config(current)
        current['llm'] = llm

        if name in llm:
            return {"success": False, "error": f"Provider '{name}' already exists"}

        # 添加新 provider
        llm[name] = {
            'api_key': data.get('api_key', ''),
            'base_url': data.get('base_url', 'https://api.openai.com/v1'),
            'model': data.get('model', 'gpt-4o'),
            'provider_type': data.get('provider_type', 'openai_compatible'),
            'timeout': data.get('timeout', 120),
            'temperature': data.get('temperature', 0.8),
            'max_tokens': data.get('max_tokens', 2000),
            'top_p': data.get('top_p', 0.9),
            'enabled': data.get('enabled', True),
        }

        save_config(current)
        runtime_reloaded = reload_bot_runtime()
        return {
            "success": True,
            "message": (
                f"Provider '{name}' added and applied"
                if runtime_reloaded
                else f"Provider '{name}' added"
            ),
            "runtime_reloaded": runtime_reloaded,
        }
    except Exception as e:
        return {"success": False, "error": str(e) if e else "Unknown error"}


@app.delete("/api/providers/{name}")
async def delete_provider(name: str):
    """删除 LLM provider"""
    try:
        current = load_config()
        llm = normalize_llm_config(current)

        if name not in llm:
            return {"success": False, "error": f"Provider '{name}' not found"}
        if name in ('primary',):
            return {"success": False, "error": "Cannot delete primary provider"}

        del llm[name]
        save_config(current)
        runtime_reloaded = reload_bot_runtime()
        return {
            "success": True,
            "message": (
                f"Provider '{name}' deleted and applied"
                if runtime_reloaded
                else f"Provider '{name}' deleted"
            ),
            "runtime_reloaded": runtime_reloaded,
        }
    except Exception as e:
        return {"success": False, "error": str(e) if e else "Unknown error"}


@app.post("/api/providers/{name}/test")
async def test_provider(name: str):
    """测试 provider 连接"""
    try:
        current = load_config()
        # 先检查 llm.primary/llm.fallback，再检查 providers
        provider_config = normalize_llm_config(current).get(name)
        if not provider_config:
            provider_config = current.get('providers', {}).get(name)
        if not provider_config:
            return {"success": False, "error": f"Provider '{name}' not found"}
        provider_config = normalize_minimax_provider(provider_config)

        from modules.llm.openai_provider import create_provider
        test_provider = create_provider(
            provider_config.get('provider_type', 'openai_compatible'),
            {
                'api_key': provider_config.get('api_key', ''),
                'base_url': provider_config.get('base_url', 'https://api.openai.com/v1'),
                'model': provider_config.get('model', 'gpt-4o'),
                'timeout': 30,
                'provider_type': provider_config.get('provider_type', 'openai_compatible'),
            }
        )

        from modules.llm.base import ChatRequest, ChatMessage
        resp = await test_provider.chat(ChatRequest(
            messages=[ChatMessage(role="user", content="Hi, respond with OK")],
            temperature=0.1,
            max_tokens=10,
        ))

        return {"success": True, "response": resp.content[:100]}
    except Exception as e:
        import traceback
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"测试模型提供商失败：{error_msg}\n{traceback.format_exc()}")
        return {"success": False, "error": error_msg}


@app.post("/api/vision/test")
async def test_vision(request: Request):
    """测试视觉模型连接（与 LLM 相同创建方式，但用 image.vision 独立配置）"""
    try:
        data = await request.json()
        api_key = (data.get("api_key") or "").strip()
        if api_key.startswith('*'):
            current = load_config()
            image = current.get("image", {}) or {}
            rich_media_image = (current.get("rich_media", {}) or {}).get("image", {}) or {}
            vision_config = dict(rich_media_image.get("vision", {}) or {})
            vision_config.update(image.get("vision", {}) or {})
            api_key = str(vision_config.get("api_key", "")).strip()
        if not api_key:
            return {"success": False, "error": "API Key 不能为空"}
        provider_type = data.get("provider_type") or "openai_compatible"
        base_url = (data.get("base_url") or "").strip()
        model = (data.get("model") or "").strip()
        if not base_url or not model:
            return {"success": False, "error": "Base URL 和模型不能为空"}
        vision_config = normalize_minimax_provider({
            "provider_type": provider_type,
            "base_url": base_url,
            "model": model,
        })
        provider_type = vision_config["provider_type"]
        base_url = vision_config["base_url"]

        from modules.llm.openai_provider import create_provider
        from modules.llm.base import ChatRequest, ChatMessage
        test_provider = create_provider(
            provider_type,
            {
                'api_key': api_key,
                'base_url': base_url,
                'model': model,
                'timeout': 30,
                'provider_type': provider_type,
            },
        )
        resp = await test_provider.chat(ChatRequest(
            messages=[ChatMessage(role="user", content="Hi, respond with OK")],
            temperature=0.1,
            max_tokens=10,
        ))
        return {"success": True, "response": resp.content[:100]}
    except Exception as e:
        import traceback
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"测试视觉模型失败：{error_msg}\n{traceback.format_exc()}")
        return {"success": False, "error": error_msg}


@app.post("/api/test/generate")
async def test_generate(request: Request):
    if not bot_instance:
        return {"success": False, "error": "Bot not initialized"}
    data = await request.json()
    message = data.get("message", "")
    if not message:
        return {"success": False, "error": "Message required"}
    try:
        reply = await bot_instance.reply_generator.generate(
            context_prompt="[测试模式]",
            current_message=message,
            emotional_state=(
                bot_instance.emotional_manager.get_state("test")
                if bot_instance.emotional_manager.enabled
                else None
            )
        )
        return {"success": True, "reply": reply}
    except Exception as e:
        return {"success": False, "error": str(e) if e else "Unknown error"}


@app.get("/api/logs")
async def get_logs():
    # 必须返回 text/plain 而非裸 str，否则 FastAPI 会按 JSON 转义把换行变成字面 \n。
    for log_file in (BASE_DIR / "logs" / "bot.log", Path("/app/logs/bot.log")):
        if log_file.exists():
            lines = log_file.read_text(encoding='utf-8', errors='replace').splitlines()[-200:]
            return Response(content="\n".join(lines), media_type="text/plain; charset=utf-8")
    text = "\n".join(list(LOG_BUFFER)[-200:]) or "暂无日志"
    return Response(content=text, media_type="text/plain; charset=utf-8")


@app.post("/api/restart")
async def restart():
    import subprocess
    subprocess.Popen(["docker", "restart", "group-chat-bot"])
    return {"success": True}


def run_dashboard(bot, host: str = "0.0.0.0", port: int = 30080):
    set_bot(bot)
    logger.info(f"正在启动 Web 管理面板：{host}:{port}")
    # Uvicorn 的启动信息由框架固定输出英文；保留告警/错误，避免混入 Bot 中文日志。
    uvicorn.run(app, host=host, port=port, log_level="warning")
