"""
爱丽丝 (Alice) - 群聊AI伙伴
基于 AstrBot 设计的增强版主入口
"""
import asyncio
from dataclasses import dataclass, replace
import json
import logging
import random
import re
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional, Union

import yaml

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from core.adapter.qq_adapter import QQAdapter
from core.adapter.official_adapter import OfficialQQAdapter
from core.adapter.base import Message
from core.adapter.rich_media import DEFAULT_VISION_PROMPT, RichMediaEnricher
from core.config_store import load_config as load_config_file, save_config as save_config_file

from modules.llm.openai_provider import create_provider, LLMProvider
from modules.llm.health import HealthTrackedProvider, ProviderHealth
from modules.llm.usage import (
    DEFAULT_RETENTION_DAYS,
    TokenUsageCollector,
    tag_provider,
    unwrap_provider,
)
from modules.memory.storage import MemoryStorage, AsyncMemoryStorage, Memory
from modules.memory.context import (
    ContextManager,
    asks_about_unseen_media,
    is_unresolved_media,
)
from modules.group_analysis import GroupDailyAnalysis
from modules.meme_manager import MemeManager
from modules.poke_handler import PokeResponder
from modules.meme_categorizer import (
    BLOCKED_TAG,
    NON_MEME_TAG,
    PENDING_TAG,
    MemeCategorizer,
    sniff_media_type,
)

from modules.personality.personality import Personality
from modules.personality.emotional_state import EmotionalManager
from modules.personality.speaking_style import SpeakingStyleManager, SpeakingStyle
from modules.personality.group_learning import (
    clean_message_text,
    compute_style_stats,
    drop_learned_keys,
    filter_catchphrases,
    load_all_learned,
    load_universal_style,
    merge_flavor_history,
    recent_messages_by_session,
    sanitize_nicknames,
    save_learned,
    save_universal_style,
    style_from_stats,
    verify_candidates,
)
from modules.personality.typo import TypoGenerator

from modules.social.awareness import SocialAwarenessManager, SocialContext, TriggerDetector
from modules.social.attention import AttentionManager, AttentionKeywordsDetector
from modules.social.fatigue import FatigueManager
from modules.social.enhanced_decider import EnhancedSpeakingDecider
from modules.social.conversation_floor import ActionType, ConversationFloorManager
from modules.social.conversation_judge import (
    ConversationJudge,
    ConversationJudgeResult,
    pragmatic_mismatch_verdict,
)
from modules.social.session_awareness import SessionAwareness

from modules.reply.generator import ReplyGenerator, ThinkingDelay, ResponseFilter
from modules.reply.quote_policy import (
    REASON_NO_TARGET,
    collect_busy_stats,
    decide_quote,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
# 容器重建会连带销毁 `docker logs` 的历史：之前每次 `docker compose up -d
# --force-recreate` 之后，昨天以前的日志就再也查不到了，出了问题只能靠
# 内存里的片段反推。logs/ 是挂载卷，补一份滚动文件日志，日志就能跨重启留存。
# 测试也在同一个目录下跑 pytest，测试里的异常栈会写进同一份日志，看起来像
# 线上故障。跑测试时不挂文件日志。
if "pytest" not in sys.modules:
    try:
        from logging.handlers import RotatingFileHandler

        _log_dir = Path(__file__).resolve().parent / "logs"
        _log_dir.mkdir(parents=True, exist_ok=True)
        _file_handler = RotatingFileHandler(
            _log_dir / "bot.log",
            maxBytes=20 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        _file_handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ))
        logging.getLogger().addHandler(_file_handler)
    except Exception as _log_file_error:  # 写不了文件日志不该拖垮启动
        logging.getLogger(__name__).warning(
            "写文件日志失败（继续只输出到 stdout）：%s", _log_file_error
        )
# 第三方组件的信息日志通常是英文且重复；保留警告和错误，避免污染 Bot 中文日志。
for _quiet_logger_name in (
    "asyncio",
    "jieba",
    "websockets",
    "websockets.server",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
):
    logging.getLogger(_quiet_logger_name).setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

MINIMAX_OPENAI_BASE_URL = "https://api.minimax.cn/v1"


def _normalize_llm_provider_config(config: dict | None) -> dict:
    """统一 MiniMax 到 OpenAI 兼容协议，同时保留其它 Provider 的显式配置。"""
    normalized = dict(config or {})
    provider_type = str(
        normalized.get("provider_type") or "openai_compatible"
    ).strip().lower()
    base_url = str(normalized.get("base_url") or "").strip()
    model = str(normalized.get("model") or "").strip().lower()
    base_lower = base_url.lower()
    # Responses API 是独立的协议形态（input/instructions/output_text），
    # 不能被下面的 MiniMax 归一化改写成 chat/completions，否则请求体会不兼容。
    if provider_type in ("responses", "openai_responses"):
        normalized["provider_type"] = provider_type
        return normalized
    is_minimax = (
        provider_type == "minimax"
        or "api.minimaxi.com" in base_lower
        or "api.minimax.cn" in base_lower
        or ("minimax" in model and provider_type in {"anthropic", "claude"})
    )
    if is_minimax:
        normalized["provider_type"] = "openai_compatible"
        normalized["base_url"] = MINIMAX_OPENAI_BASE_URL
    else:
        normalized["provider_type"] = provider_type or "openai_compatible"
    return normalized

# 第一人称代词：只认「我」会漏掉习惯说「俺」「咱」的人——他们的自述永远
# 匹配不上，画像里就只剩零碎日常，提炼不出东西。
FIRST_PERSON_PRONOUNS = ("我", "俺", "咱")
_SELF_PREDICATES = (
    "叫", "是", "喜欢", "爱", "的生日", "在", "住", "养", "家",
    "的工作", "今年", "对象", "男票", "女票", "老婆", "老公",
    # 家庭成员：家庭构成是关于这个人生活的稳定事实
    "爸", "妈", "爸妈", "父母",
)
PERSONAL_KEYWORDS = [
    pronoun + predicate
    for pronoun in FIRST_PERSON_PRONOUNS
    for predicate in _SELF_PREDICATES
] + ["记得我", "我叫什么"]


@dataclass
class _MessageFlowState:
    session_id: str
    is_reply_to_bot: bool
    continuing: bool
    rich_trigger: dict[str, Any]
    rich_reasons: list[str]
    rich_directed: bool
    recent_context_for_judgement: list[Any]
    message_version: int | None
    # 群日报归档的写入任务。视觉识别完成后要等它落库，才能回填真实描述。
    archive_task: asyncio.Task | None = None


class GroupChatBot:
    """
    爱丽丝 (Alice) - 群聊AI伙伴

    核心理念：模拟真实人类发言行为
    1. 发言概率系统（初始2%，有人回复后80%）
    2. 注意力机制（追踪用户关注度）
    3. 情绪系统（检测正负面关键词）
    4. 疲劳系统（长时间对话后概率下降）
    5. 错字生成器（模拟真人打字错误）
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self.config = None
        self.personality = None
        # 分群人格提示词：{group_id: persona_prompt}，空表示沿用全局人格
        self.group_personas: dict[str, str] = {}
        # 分群说话风格：{group_id: SpeakingStyle}
        self.group_styles: dict = {}
        # 人格模板缓存，随每次重建失效
        self._persona_cache: dict[str, dict] = {}

        # 核心组件
        self.llm_providers: dict[str, LLMProvider] = {}  # 多 provider 支持
        self.active_provider_id: str = "primary"  # 当前激活的 provider
        # 各 provider 的健康状态（谁在失败、失败几次、最后一次错误）
        # 落盘到 data/，重启后仍能知道主模型是不是还挂着。
        self.llm_health = ProviderHealth("data/llm_health.json")
        self.qq_adapter: Optional[Union[QQAdapter, OfficialQQAdapter]] = None

        # 记忆系统
        self.memory_storage: Optional[AsyncMemoryStorage] = None
        self.context_manager: Optional[ContextManager] = None

        # 人格系统
        self.emotional_manager: Optional[EmotionalManager] = None
        self.speaking_style_manager: Optional[SpeakingStyleManager] = None
        self.typo_generator: Optional[TypoGenerator] = None

        # 社交系统
        self.social_awareness: Optional[SocialAwarenessManager] = None
        self.trigger_detector: Optional[TriggerDetector] = None
        self.attention_manager: Optional[AttentionManager] = None
        self.attention_keywords_detector: Optional[AttentionKeywordsDetector] = None
        self.fatigue_manager: Optional[FatigueManager] = None
        self.speaking_decider: Optional[EnhancedSpeakingDecider] = None
        self.conversation_floor_manager: Optional[ConversationFloorManager] = None
        self.conversation_judge: Optional[ConversationJudge] = None

        # 回复生成
        self.reply_generator: Optional[ReplyGenerator] = None
        self.thinking_delay: Optional[ThinkingDelay] = None
        self.response_filter: Optional[ResponseFilter] = None
        self.meme_manager: Optional[MemeManager] = None
        self.poke_responder: Optional[PokeResponder] = None

        # 状态
        self._running = False
        self._tasks: list[asyncio.Task] = []
        self._start_time: float = 0
        # 每会话正在进行的回复生成任务（同一会话同时只生成一条回复）
        self._reply_tasks: dict[str, asyncio.Task] = {}
        self._reply_task_decisions: dict[str, dict] = {}
        # 只保护同一会话的快速入库/状态更新；LLM 目标判断在锁外执行，
        # 避免一次 8 秒的判断阻塞后续群消息进入上下文。
        self._message_ingest_locks: dict[str, asyncio.Lock] = {}
        # 目标判断按到达顺序完成，避免多个 LLM 调用乱序返回后旧消息反过来
        # 抢占新消息的回复任务；它不影响前面的快速入库。
        self._conversation_judge_locks: dict[str, asyncio.Lock] = {}
        # 同一会话的入站版本号。目标判断可能排队数秒，版本号用来在真正
        # 调模型前丢弃已经被后续群消息覆盖的普通候选，减少过期判断和费用。
        self._session_message_versions: dict[str, int] = {}
        # 普通群聊先短暂合并同一会话里的连续消息，再对最新消息做一次目标判断。
        # 批次有最长等待时间，避免消息持续到来时一直等不到判断。
        self._conversation_judge_batch_started_at: dict[str, float] = {}
        self._rich_media_tasks: set[asyncio.Task] = set()
        self._meme_collect_tasks: set[asyncio.Task] = set()
        # 主动戳的后台任务（宽版判定，群里每条消息都掷一次骰子）
        self._poke_tasks: set[asyncio.Task] = set()
        # 正在识别中的媒体任务。键是 (会话, 消息 id) 和 (会话, 发送者)，
        # 后者让"同一发送者紧接着追问同一张图"也能等到识别结果。
        self._media_tasks_by_message: dict[tuple[str, str], asyncio.Task] = {}
        self._media_tasks_by_sender: dict[tuple[str, str], asyncio.Task] = {}
        # 用户消息、Bot 回复等轻量记忆写入任务。单独跟踪，停止时等待/取消，
        # 避免 create_task 后进程退出导致最后几条记忆丢失。
        self._memory_tasks: set[asyncio.Task] = set()
        # 群聊纪要（滚动总结）：每 N 条消息把新聊天压缩成一条长期记忆，隔天也不会忘
        self._digest_config: dict = {}
        self._last_digest_at: dict[str, float] = {}  # session -> 上次纪要覆盖到的消息时间戳
        self._digest_tasks: dict[str, asyncio.Task] = {}  # 进行中的纪要任务
        # 群聊日报：独立保存完整群消息，避免长期记忆筛选导致日报只看到少数消息。
        self._group_analysis_config: dict = {}
        self._group_analysis_tasks: dict[str, asyncio.Task] = {}
        self._group_analysis_write_tasks: set[asyncio.Task] = set()
        self._last_group_analysis_cleanup: float = 0.0

        # 媒体轨迹：记录最近消息(时间/sender/是否纯图片/图片url)，用于判断"连图"。
        self._media_trail: dict[str, deque] = {}
        self._media_trail_limit = 30

        # 提炼不出稳定特征的人 → 记下当时的素材规模，素材没变就不再重复问 LLM
        self._profile_failed_material: dict[tuple, tuple] = {}
        # Dashboard 和 QQ 可能在不同事件循环；用线程锁防止手动/定时提炼并发覆盖画像。
        self._profile_distill_guard = threading.Lock()
        # 黑话自动清理的上次执行时间（进程内首次启动时立即检查）
        self._last_slang_cleanup: float = 0.0
        # 群聊表达习惯自动提取，手动触发与定时任务共用非阻塞锁。
        self._last_expression_learn: float = 0.0
        self._expression_learning_guard = threading.Lock()

    @property
    def _image_group_config(self) -> dict:
        return self.config.get("image", {}) or {} if self.config else {}

    async def initialize(self) -> None:
        """初始化 Bot"""
        logger.info("正在初始化 Alice（爱丽丝）……")
        self._start_time = time.time()

        # 1. 加载配置
        self._load_config()
        logger.info("✓ 配置已加载")

        # 1.5 token 用量统计：先建好采集器，后面给各个 provider 套上功能标签。
        self._init_token_usage()

        # 2. 初始化 LLM
        self._init_llm()
        logger.info("✓ 语言模型提供商已初始化")

        # 3. 初始化记忆系统
        self._init_memory()
        logger.info("✓ 记忆系统已初始化")
        # 存储就绪后才把采集器接上：没存储时用量只留在内存里。
        if self.token_usage is not None:
            self.token_usage.attach_storage(self.memory_storage)
            # 启动时先清掉保留期之外的旧记录。
            try:
                await self.token_usage.cleanup()
            except Exception as exc:
                logger.debug(f"token 用量清理失败：{exc}")

        # 3.5 初始化本地表情库；素材不进入普通记忆和 LLM 召回。
        self._init_meme_manager()
        logger.info("✓ 表情库已初始化")

        # 4. 初始化人格系统
        self._init_personality()
        logger.info("✓ 人格系统已初始化")

        # 5. 初始化社交感知
        self._init_social()
        logger.info("✓ 社交感知系统已初始化")

        # 6. 初始化回复生成
        self._init_reply_generator()
        logger.info("✓ 回复生成器已初始化")

        # 7. 初始化 QQ 适配器
        self._init_qq_adapter()
        logger.info("✓ QQ 适配器已初始化")

        elapsed = time.time() - self._start_time
        logger.info(f"爱丽丝初始化完成，耗时 {elapsed:.2f} 秒")

    def _load_config(self) -> None:
        """加载配置，如果没有则创建默认配置"""
        config_file = Path(self.config_path)

        # 确保配置目录存在
        config_file.parent.mkdir(parents=True, exist_ok=True)

        if not config_file.exists():
            # 创建默认配置文件
            logger.info("未找到配置文件，正在创建默认配置...")
            default_config = self._get_default_config()
            save_config_file(default_config, config_file)
            self.config = default_config
            logger.info(f"✓ 默认配置已创建：{config_file}")
        else:
            self.config = load_config_file(config_file)

        # 加载人格配置
        personality_config = self.config.get("personality", {})
        self.personality = Personality.from_dict(personality_config)

        # 学到的东西要在建人格之前就读进来：通用说话风格是覆盖在配置之上的，
        # 晚读一步，下面 _init_personality 就会先按旧数值建一遍。
        self._reload_learned()

        logger.info(
            f"机器人名称：{self.personality.name}，昵称：{self.personality.nickname}"
        )

        # 消息新鲜度：QQ 掉线恢复后 NapCat 会一次性倒灌离线期间的消息。
        # 这些消息已经过去很久，逐条走判断/生成既没有意义，也会造成短时间内
        # 收发密集（QQ 风控的高危行为），所以按消息自带时间戳直接丢弃。
        freshness_config = self.config.get("freshness", {}) or {}
        self._freshness_config = {
            "enabled": bool(freshness_config.get("enabled", True)),
            "group_max_age_seconds": max(
                30.0, float(freshness_config.get("group_max_age_seconds", 300))
            ),
            "directed_max_age_seconds": max(
                60.0, float(freshness_config.get("directed_max_age_seconds", 1800))
            ),
            "private_max_age_seconds": max(
                60.0, float(freshness_config.get("private_max_age_seconds", 3600))
            ),
        }
        self._stale_backlog_count = 0

    def _init_llm(self) -> None:
        """初始化 LLM providers - 支持 llm 和 providers 两个配置结构"""
        llm_config = self.config.get("llm", {})
        providers_config = self.config.get("providers", {})
        self.llm_providers = {}

        # 兼容旧版 llm.api_key/model 扁平结构，统一视为 primary Provider。
        legacy_keys = {"api_key", "base_url", "model", "provider_type"}
        legacy_llm = (
            isinstance(llm_config, dict)
            and legacy_keys.intersection(llm_config)
            and not any(isinstance(value, dict) for value in llm_config.values())
        )
        if legacy_llm:
            llm_config = {"primary": llm_config}

        # 合并两个配置源，providers 优先级更高
        all_providers = {**llm_config, **providers_config}

        # 初始化所有 providers
        for name, provider_config in all_providers.items():
            if isinstance(provider_config, dict) and provider_config.get("enabled", True):
                try:
                    provider_config = _normalize_llm_provider_config(provider_config)
                    provider = create_provider(
                        provider_config.get("provider_type", "openai_compatible"),
                        {
                            "provider_type": provider_config.get("provider_type", "openai_compatible"),
                            "api_key": provider_config.get("api_key", ""),
                            "base_url": provider_config.get("base_url", "https://api.openai.com/v1"),
                            "model": provider_config.get("model", "gpt-4o"),
                            "timeout": provider_config.get("timeout", 120),
                            "temperature": provider_config.get("temperature", 0.8),
                            "max_tokens": provider_config.get("max_tokens", 2000),
                            "top_p": provider_config.get("top_p", 0.9),
                            # 仅 Responses Provider 使用：服务端联网搜索开关、
                            # 输出上限（reasoning token 计入其中，需留余量）、
                            # 推理档位（不设 low 时辅助任务会被推理吃空预算）。
                            "web_search": provider_config.get("web_search", False),
                            "max_output_tokens": provider_config.get("max_output_tokens"),
                            "reasoning_effort": provider_config.get("reasoning_effort", "low"),
                            # 声明了服务端搜索的那一轮的温度上限（见 generator
                            # 的 _apply_server_search_guardrails）。不配则用内置 0.3。
                            "search_temperature": provider_config.get("search_temperature"),
                        }
                    )
                    # 套上健康记录壳：主模型被封、被限流这类故障要能从日志和
                    # 面板上看出来，而不是悄悄回退到备用模型、回复质量悄悄降级。
                    provider = HealthTrackedProvider(provider, name, self.llm_health)
                    self.llm_providers[name] = provider
                    logger.info(
                        f"✓ 语言模型提供商「{name}」：地址={provider_config.get('base_url')}，"
                        f"模型={provider_config.get('model')}"
                    )
                except Exception as e:
                    logger.error(f"✗ 初始化语言模型提供商「{name}」失败：{e}")

        # 设置激活的 provider（优先级：primary > claude > siliconflow > 其他）
        priority_order = ["primary", "minimax", "siliconflow", "nvidia", "ark"]
        self.active_provider_id = None
        for priority_name in priority_order:
            if priority_name in self.llm_providers:
                self.active_provider_id = priority_name
                break

        if not self.active_provider_id and self.llm_providers:
            self.active_provider_id = next(iter(self.llm_providers))

        if not self.llm_providers:
            logger.error("没有可用的语言模型提供商！")
        else:
            routes = self.config.get("llm_routing", {}) or {}
            reply_id = str(routes.get("reply") or "").strip() or str(
                self.active_provider_id or ""
            )
            if self._reply_model_degraded():
                logger.warning(
                    "⚠️ 回复主模型「%s」处于降级状态：本轮只回应直接 @/引用，"
                    "其余群聊消息一律沉默（恢复后自动解除）",
                    reply_id,
                )
            elif reply_id:
                logger.info("✓ 回复主模型「%s」状态正常", reply_id)

    def get_active_provider(self) -> Optional[LLMProvider]:
        """获取当前激活的 provider"""
        return self.llm_providers.get(self.active_provider_id)

    def _init_token_usage(self) -> None:
        """初始化 token 用量统计。

        统计只回答"钱花在哪了"，默认保留最近 7 天，够看趋势就行。
        """
        usage_config = self.config.get("llm_usage", {}) or {}
        if not isinstance(usage_config, dict):
            usage_config = {}
        enabled = bool(usage_config.get("enabled", True))
        try:
            retention_days = int(
                usage_config.get("retention_days", DEFAULT_RETENTION_DAYS)
                or DEFAULT_RETENTION_DAYS
            )
        except (TypeError, ValueError):
            retention_days = DEFAULT_RETENTION_DAYS
        self.token_usage = TokenUsageCollector(
            retention_days=retention_days,
            enabled=enabled,
        )
        if enabled:
            logger.info(
                "✓ Token 用量统计：启用=True，保留=%s 天",
                self.token_usage.retention_days,
            )
        else:
            logger.info("✓ Token 用量统计：已关闭")

    def _tagged_provider(self, provider: Any, site: str) -> Any:
        """给 provider 套上功能标签，调用消耗就记在这个功能点上。"""
        collector = getattr(self, "token_usage", None)
        if collector is None or not collector.enabled:
            return provider
        return tag_provider(provider, site, collector)

    def _get_routed_provider(self, role: str) -> Optional[LLMProvider]:
        """获取某个功能显式指定的 Provider。

        功能路由只保存 Provider 名称，不重复保存 API Key 和模型参数。未配置、
        指向不存在的 Provider，或 Provider 已停用时返回 None，由调用方回退到
        原有的默认 Provider，保证旧配置行为不变。
        """
        routes = self.config.get("llm_routing", {}) or {}
        if not isinstance(routes, dict):
            return None
        provider_id = str(routes.get(role) or "").strip()
        if not provider_id:
            return None
        provider = self.llm_providers.get(provider_id)
        if provider is None:
            logger.warning(
                "LLM 功能路由 %s 指向不存在或未启用的 Provider「%s」，回退默认模型",
                role,
                provider_id,
            )
        return provider

    def _get_provider_for_role(
        self,
        role: str,
        fallback: Optional[LLMProvider] = None,
    ) -> Optional[LLMProvider]:
        """按功能选择 Provider；没有路由时沿用指定回退或当前主模型。

        返回的 provider 已经套上功能标签，这次调用的 token 消耗会记到
        role 对应的功能点上。
        """
        provider = self._get_routed_provider(role) or (
            fallback if fallback is not None else self.get_active_provider()
        )
        return self._tagged_provider(provider, role)

    def _reply_fallback_provider(self) -> Optional[LLMProvider]:
        """回复生成器的备用 Provider；路由回激活模型时返回 None。

        `reply` 被路由到非激活 Provider 时（例如主对话走第三方中转）留一个备用
        模型：中转偶发「HTTP 200 但 choices 为空」会让整条回复丢失（generator
        原先只会 `_give_up_reply`），有备用就能换一家重试而不是直接沉默。
        没有配第二家、或 reply 就指向激活模型时，返回 None 表示不做回退。
        """
        reply_provider = self._get_provider_for_role("reply")
        active_provider = self.get_active_provider()
        if reply_provider is None or active_provider is None:
            return None
        # 套了计量标签之后两个实例不再相同，要比到底层 provider。
        if unwrap_provider(reply_provider) is active_provider:
            return None
        return self._tagged_provider(active_provider, "reply_fallback")

    def _reply_model_degraded(self) -> bool:
        """回复用的主模型是否处于故障降级（最近一次调用失败）。

        主模型挂掉后所有回复都会回退到备用模型，备用模型接不住上下文，主动
        接话基本都是答非所问；降级期间只回应明确对 Bot 说的话。
        """
        try:
            routes = self.config.get("llm_routing", {}) or {}
            provider_id = str(routes.get("reply") or "").strip()
            if not provider_id:
                provider_id = str(self.active_provider_id or "")
            if not provider_id:
                return False
            return provider_id in set(self.llm_health.degraded_providers())
        except Exception:
            return False

    def _init_memory(self) -> None:
        """初始化记忆系统"""
        memory_config = self.config.get("memory", {})
        self.long_term_memory_enabled = bool(
            memory_config.get("enable_long_term_memory", True)
        )
        self.memory_share_across_sessions = bool(
            memory_config.get("share_across_sessions", False)
        )

        self.memory_storage = AsyncMemoryStorage(
            MemoryStorage(
                memory_config.get("db_path", "data/memory.db"),
                share_across_sessions=self.memory_share_across_sessions,
            )
        )

        logger.info(
            "✓ 长期记忆：启用=%s，跨会话共享=%s",
            self.long_term_memory_enabled,
            self.memory_share_across_sessions,
        )

        # 嵌入+重排服务（无 key 时自动回退 TF-IDF）
        from modules.memory.embedding import EmbeddingRerankService
        embed_config = memory_config.get("embedding", {}) or {}
        embed_service = EmbeddingRerankService(embed_config)
        self.memory_storage._storage.set_embedding_service(embed_service)
        if embed_service.enabled:
            logger.info(
                f"✓ 嵌入服务已启用：向量模型={embed_service.embed_model}，"
                f"重排模型={embed_service.rerank_model}"
            )
        else:
            logger.info("嵌入服务未配置（无 API 密钥），记忆检索使用 TF-IDF 回退")

        self.context_manager = ContextManager(
            max_messages=memory_config.get("context_window_size", 30),
            max_age_hours=memory_config.get("context_max_age_hours", 2)
        )

        # 记忆检索参数（向量检索 + 时间衰减）
        self.memory_search_top_k = memory_config.get("retrieval_top_k", 5)
        self.memory_half_life_days = memory_config.get("half_life_days", 30)
        self.memory_similarity_weight = memory_config.get("similarity_weight", 0.85)
        self.memory_decay_presets = {
            "semantic": {"half_life_days": 90, "max_age_days": 365},
            "session_summary": {"half_life_days": 45, "max_age_days": 180},
            "episodic": {"half_life_days": 14, "max_age_days": 90},
            "expression_pattern": {"half_life_days": 90, "max_age_days": 365},
        }
        # 衰减清理任务的上次执行时间（初始为"从未"）
        self._last_decay_run: float = 0.0

        # 群聊纪要配置：把固定条数的群聊滚动总结成长期记忆
        digest_cfg = memory_config.get("digest", {}) or {}
        self._digest_config = {
            "enabled": digest_cfg.get("enabled", True),
            "interval_messages": digest_cfg.get("interval_messages", 20),
            "min_messages": digest_cfg.get("min_messages", 10),
            "max_tokens": digest_cfg.get("max_tokens", 200),
        }
        logger.info(
            f"✓ 群聊纪要：启用={self._digest_config['enabled']}，"
            f"每{self._digest_config['interval_messages']}条消息总结一次"
        )

        # 群聊日报：默认到点自动生成并发送；Dashboard 手动触发不受 auto_enabled 影响。
        self._load_group_analysis_config(memory_config)

        # 用户画像：从情景记忆提炼爱丽丝对每个群友的第一人称印象（semantic 记忆）
        profile_cfg = memory_config.get("profile", {}) or {}
        self._profile_config = {
            "enabled": profile_cfg.get("enabled", True),
            "interval_minutes": int(profile_cfg.get("interval_minutes", 30)),
            "min_facts": max(1, int(profile_cfg.get("min_facts", 2))),
            # 日常发言也参与提炼：有足够多的日常发言时，即使自述少也能画像
            "daily_min_messages": max(3, int(profile_cfg.get("daily_min_messages", 8))),
            "daily_window_days": max(3, int(profile_cfg.get("daily_window_days", 15))),
            # 已有画像后，日常新增消息达到该数量才重炼（避免每次发言都刷）
            "refresh_daily_count": max(1, int(profile_cfg.get("refresh_daily_count", 5))),
            # MBTI 是额外的娱乐向分析；已有结果时积累更多新素材再刷新，降低调用量。
            "mbti_refresh_daily_count": max(
                1, int(profile_cfg.get("mbti_refresh_daily_count", 12))
            ),
            # MBTI 性格倾向分析（与画像共用素材，每次更新画像多一次 LLM 调用）
            "mbti_enabled": bool(profile_cfg.get("mbti_enabled", True)),
            # 对短句/回复句补充同会话上下文，只用于消歧，不作为目标用户证据
            "context_enabled": bool(profile_cfg.get("context_enabled", True)),
            "context_neighbors": max(
                1, min(3, int(profile_cfg.get("context_neighbors", 2)))
            ),
            "context_max_targets": max(
                1, min(20, int(profile_cfg.get("context_max_targets", 12)))
            ),
        }
        self._last_profile_distill: float = 0.0
        logger.info(
            f"✓ 用户画像：启用={self._profile_config['enabled']}，"
            f"每{self._profile_config['interval_minutes']}分钟提炼一次（自述+日常发言）"
        )

        # 群聊黑话：定时从聊天记录提取群内特有的梗/称呼，回复时按需注入
        slang_cfg = memory_config.get("slang", {}) or {}
        cleanup_cfg = slang_cfg.get("cleanup", {}) or {}
        self._slang_config = {
            "enabled": bool(slang_cfg.get("enabled", True)),
            "interval_hours": max(1, int(slang_cfg.get("interval_hours", 24))),
            "lookback_hours": max(6, int(slang_cfg.get("lookback_hours", 48))),
            "max_inject": max(1, int(slang_cfg.get("max_inject", 8))),
            "cleanup": {
                "enabled": bool(cleanup_cfg.get("enabled", True)),
                "interval_hours": max(1, int(cleanup_cfg.get("interval_hours", 24))),
                "lookback_hours": max(24, int(cleanup_cfg.get("lookback_hours", 168))),
                "max_entries": max(1, int(cleanup_cfg.get("max_entries", 40))),
            },
        }
        self._last_slang_extract: float = 0.0
        logger.info(
            f"✓ 群聊黑话：启用={self._slang_config['enabled']}，"
            f"每{self._slang_config['interval_hours']}小时提取一次；"
            f"自动清理={self._slang_config['cleanup']['enabled']}，"
            f"每{self._slang_config['cleanup']['interval_hours']}小时检查一次"
        )

        expression_cfg = memory_config.get("expression_learning", {}) or {}
        self._expression_learning_config = {
            "enabled": bool(expression_cfg.get("enabled", True)),
            "interval_hours": max(1, int(expression_cfg.get("interval_hours", 24))),
            "lookback_hours": max(6, int(expression_cfg.get("lookback_hours", 48))),
            "min_messages": max(6, int(expression_cfg.get("min_messages", 10))),
            "max_inject": max(1, min(3, int(expression_cfg.get("max_inject", 3)))),
        }
        logger.info(
            "✓ 群聊表达习惯：启用=%s，每%s小时学习一次，回看%s小时",
            self._expression_learning_config["enabled"],
            self._expression_learning_config["interval_hours"],
            self._expression_learning_config["lookback_hours"],
        )

        self._load_style_learning_config(memory_config)

    def _load_style_learning_config(self, memory_config: dict | None = None) -> None:
        """重建「按群学说话风格」的配置，面板改完能热生效。"""
        memory_config = (
            memory_config
            if isinstance(memory_config, dict)
            else (self.config.get("memory", {}) or {})
        )
        style_cfg = memory_config.get("style_learning", {}) or {}
        if not isinstance(style_cfg, dict):
            style_cfg = {}
        self._style_learning_config = {
            "enabled": bool(style_cfg.get("enabled", True)),
            # 风格是慢变量，按天学就够；学太勤容易跟着一时的情绪跑。
            "interval_hours": max(1, int(style_cfg.get("interval_hours", 24))),
            "lookback_hours": max(24, int(style_cfg.get("lookback_hours", 168))),
            # 少于这个条数不学：样本太少时中位句长抖得厉害。
            "min_samples": max(20, int(style_cfg.get("min_samples", 40))),
        }
        self._last_style_learn = float(getattr(self, "_last_style_learn", 0.0) or 0.0)
        if not hasattr(self, "_style_learning_guard"):
            self._style_learning_guard = threading.Lock()
        logger.info(
            "✓ 群聊说话风格学习：启用=%s，每%s小时一次，回看%s小时，样本门槛%s条",
            self._style_learning_config["enabled"],
            self._style_learning_config["interval_hours"],
            self._style_learning_config["lookback_hours"],
            self._style_learning_config["min_samples"],
        )

    def _load_group_analysis_config(self, memory_config: dict) -> None:
        """重建群聊日报配置。

        单独抽成一个方法，是为了面板改完配置能热生效 —— 之前这段只写在
        ``_init_memory`` 里，改完「群聊日报」那一栏要重启容器才生效。
        """
        analysis_cfg = (memory_config or {}).get("group_analysis", {}) or {}
        auto_times = analysis_cfg.get("auto_times", analysis_cfg.get("auto_time", "22:30-23:30"))
        if isinstance(auto_times, str):
            auto_times = [auto_times]
        if not isinstance(auto_times, list):
            auto_times = ["22:30-23:30"]
        # 日报发送格式：image（默认，发图片）／markdown（发 Markdown 文本）／
        # both（图片 + Markdown 文本各一条）／markdown_image（文字 + 一张图，
        # 图走素材库引用）。
        # 图片渲染依赖字体和 Pillow，环境一变就可能挂，所以文本那条命一直留着。
        report_format = str(analysis_cfg.get("report_format") or "image").strip().lower()
        if report_format not in ("image", "markdown", "both", "markdown_image"):
            report_format = "image"
        self._group_analysis_config = {
            "enabled": bool(analysis_cfg.get("enabled", True)),
            "auto_enabled": bool(analysis_cfg.get("auto_enabled", True)),
            "auto_times": [str(value).strip() for value in auto_times if str(value).strip()][:8]
            or ["22:30-23:30"],
            "min_messages": max(3, min(5000, int(analysis_cfg.get("min_messages", 10)))),
            "max_messages": max(20, min(5000, int(analysis_cfg.get("max_messages", 500)))),
            "max_prompt_chars": max(4000, min(60000, int(analysis_cfg.get("max_prompt_chars", 24000)))),
            "max_topics": max(1, min(10, int(analysis_cfg.get("max_topics", 5)))),
            # 金句区已取消（日报只保留逆天语录），这两个值是逆天语录的条数上限和
            # 入选门槛分：宁缺毋滥，够不上门槛的一天可以一条都没有。
            "max_unhinged_quotes": max(
                1, min(8, int(analysis_cfg.get("max_unhinged_quotes", 4)))
            ),
            "unhinged_min_score": max(
                0, min(100, int(analysis_cfg.get("unhinged_min_score", 75)))
            ),
            "max_titles": max(1, min(8, int(analysis_cfg.get("max_titles", 5)))),
            "max_tokens": max(400, min(6000, int(analysis_cfg.get("max_tokens", 2400)))),
            "max_report_chars": max(1200, min(10000, int(analysis_cfg.get("max_report_chars", 3000)))),
            "retention_days": max(3, min(365, int(analysis_cfg.get("retention_days", 30)))),
            "send_report": bool(analysis_cfg.get("send_report", True)),
            "retries": max(1, min(8, int(analysis_cfg.get("retries", 2)))),
            "avatars_enabled": bool(analysis_cfg.get("avatars_enabled", True)),
            "avatar_cache_days": max(1, min(365, int(analysis_cfg.get("avatar_cache_days", 7)))),
            "avatar_max_count": max(1, min(30, int(analysis_cfg.get("avatar_max_count", 12)))),
            "avatar_timeout": max(1.0, min(20.0, float(analysis_cfg.get("avatar_timeout", 6)))),
            "report_format": report_format,
        }
        logger.info(
            "✓ 群聊日报：启用=%s，自动生成=%s，时间=%s，格式=%s",
            self._group_analysis_config["enabled"],
            self._group_analysis_config["auto_enabled"],
            ",".join(self._group_analysis_config["auto_times"]),
            self._group_analysis_config["report_format"],
        )

    def _init_meme_manager(self) -> None:
        """初始化本地表情包素材库。"""
        meme_config = self.config.get("meme_manager", {}) or {}
        self.meme_manager = MemeManager(
            meme_config,
            base_dir=Path(__file__).resolve().parent,
        )
        # 自动归类（看图分析 + 选分类）相关的开关与节奏。
        self._meme_categorize_enabled = bool(
            meme_config.get("auto_categorize_enabled", True)
        )
        try:
            self._meme_categorize_interval = max(
                300, int(meme_config.get("categorize_interval_seconds", 3600) or 3600)
            )
        except (TypeError, ValueError):
            self._meme_categorize_interval = 3600
        try:
            self._meme_categorize_batch = max(
                1, min(20, int(meme_config.get("categorize_batch_size", 10) or 10))
            )
        except (TypeError, ValueError):
            self._meme_categorize_batch = 10
        logger.info(
            "✓ 表情库：启用=%s，自动收集=%s，自动发送=%s，总数=%d",
            self.meme_manager.enabled,
            self.meme_manager.auto_collect_enabled,
            self.meme_manager.auto_send_enabled,
            self.meme_manager.stats().get("total", 0),
        )
        logger.info(
            "✓ 表情包自动归类：启用=%s，每 %s 秒一轮，每轮最多 %s 张",
            self._meme_categorize_enabled,
            self._meme_categorize_interval,
            self._meme_categorize_batch,
        )

    def _init_personality(self) -> None:
        """初始化人格系统"""
        speaking_config = self.config.get("speaking", {})

        # 情感管理器
        emotion_config = self.config.get("emotion", {})
        self.emotional_manager = EmotionalManager(
            enabled=emotion_config.get("enabled", True),
            decay_halflife=emotion_config.get("decay_halflife", 600),
            positive_keywords=emotion_config.get("positive_keywords", []),
            negative_keywords=emotion_config.get("negative_keywords", []),
            positive_boost=emotion_config.get("positive_boost", 0.1),
            negative_decrease=emotion_config.get("negative_decrease", 0.15),
        )

        # 说话风格（配置默认 + 学到的通用数值，两者都不来自人格提示词）
        speaking_style = SpeakingStyle.from_dict(self._global_style_config())

        self.speaking_style_manager = SpeakingStyleManager(
            speaking_style
        )

        # 错字生成器
        typing_config = self.config.get("typing_style", {})
        self.typo_generator = TypoGenerator(
            typo_error_rate=typing_config.get("typo_error_rate", 0.04),
            homophones=typing_config.get("homophones", {}),
            min_chinese_chars=typing_config.get("min_chinese_chars", 3),
            min_message_length=typing_config.get("min_message_length", 10),
        )

        # 分群人格变体（只准备提示词，运行时状态仍全局）
        self._build_group_personas()

    def _build_group_personas(self) -> None:
        """按群构建人格提示词变体。

        只覆盖提示词层面（名字、背景、性格、兴趣、禁忌）；情绪、注意力、
        发言概率这些运行时状态仍是全局的 —— 多群并发时切换全局实例会串，
        所以这里只准备文本，由调用方逐次传入生成请求。

        配置：
          groups.<群号>.persona_prompt     整段提示词，优先级最高
          groups.<群号>.persona_template   config/personas/<name>.yaml 模板名
          groups.<群号>.personality        字段覆盖，与全局人格浅合并，traits 深合并
        """
        base = self.personality.to_dict() if self.personality else {}
        base_traits = dict(base.get("traits") or {})
        self._persona_cache = {}
        # 每次重建都重读一遍学习结果，学到新东西热重载后立即生效。
        self._reload_learned()
        base_style = self._global_style_config()
        variants: dict[str, str] = {}
        styles: dict[str, SpeakingStyle] = {}
        groups = self.config.get("groups", {}) or {}
        if isinstance(groups, dict):
            for gid, group_config in groups.items():
                if not isinstance(group_config, dict):
                    continue
                gid = str(gid)

                # --- 人格提示词 ---
                raw_prompt = str(group_config.get("persona_prompt") or "").strip()
                if not raw_prompt:
                    template = str(group_config.get("persona_template") or "").strip()
                    if template:
                        loaded = self._load_persona_template(template)
                        if loaded:
                            raw_prompt = loaded.get("persona_prompt", "").strip()
                            # 模板自带说话风格，群内显式配置优先
                            if not group_config.get("speaking_style"):
                                tpl_style = loaded.get("speaking_style")
                                if isinstance(tpl_style, dict) and tpl_style:
                                    group_config = {**group_config, "speaking_style": tpl_style}
                if raw_prompt:
                    variants[gid] = raw_prompt
                else:
                    override = group_config.get("personality")
                    if isinstance(override, dict) and override:
                        merged = {**base, **override}
                        if isinstance(override.get("traits"), dict):
                            merged["traits"] = {**base_traits, **override["traits"]}
                        try:
                            variants[gid] = Personality.from_dict(merged).build_persona_prompt()
                        except Exception as exc:
                            logger.warning(f"群 {gid} 的人格配置无法解析，已跳过：{exc}")

                # --- 说话风格（长度、标点、正式度等） ---
                # 优先级：群内显式配置 > 群内学到的统计值 > 全局配置。
                # --- 说话风格（长度、标点、正式度等） ---
                # 风格数值全群共用一份（配置默认 + 学到的通用数值），只有群内
                # 显式写了 speaking_style 才单独建一个，作为手工例外。
                style_override = group_config.get("speaking_style")
                if isinstance(style_override, dict) and style_override:
                    merged_style = {**base_style, **style_override}
                    try:
                        styles[gid] = SpeakingStyle.from_dict(merged_style)
                    except Exception as exc:
                        logger.warning(f"群 {gid} 的说话风格无法解析，已跳过：{exc}")

        self.group_personas = variants
        self.group_styles = styles
        if variants or styles:
            logger.info(
                f"✓ 分群人格：{len(variants)} 个群独立提示词，"
                f"{len(styles)} 个群独立说话风格"
            )

    def _load_persona_template(self, name: str) -> dict:
        """读取 config/personas/<name>.yaml 人格模板。

        模板名只允许字母数字下划线短横线，避免 ../ 之类的路径穿越。
        读取失败只记日志返回空 dict，不阻断启动。
        """
        name = str(name or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            logger.warning(f"人格模板名不合法，已跳过：{name!r}")
            return {}
        if name in self._persona_cache:
            return self._persona_cache[name]

        path = Path(self.config_path).parent / "personas" / f"{name}.yaml"
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except FileNotFoundError:
            logger.warning(f"人格模板不存在：{path}")
            return {}
        except Exception as exc:
            logger.warning(f"人格模板读取失败 {path}：{exc}")
            return {}

        if not isinstance(data, dict):
            logger.warning(f"人格模板格式不对（应为映射）：{path}")
            return {}
        self._persona_cache[name] = data
        logger.info(f"✓ 载入人格模板：{name}（{path.name}）")
        return data

    def _persona_prompt_for(self, group_id: str | None) -> str:
        """取该群的人格提示词；没配置返回空串，表示沿用全局人格。"""
        if not group_id:
            return ""
        return (getattr(self, "group_personas", None) or {}).get(str(group_id), "")

    def _speaking_style_for(self, group_id: str | None) -> SpeakingStyle | None:
        """取该群的说话风格；没配置返回 None，表示沿用全局。"""
        if not group_id:
            return None
        return (getattr(self, "group_styles", None) or {}).get(str(group_id))

    def _reload_learned(self) -> None:
        """重读学习结果：通用的说话风格数值 + 各群的称呼/口头禅/梗。

        文件都很小（每个群一两 KB），重建人格时全量读一遍最省事；读坏了
        就当没学过，绝不能因为一个群的 JSON 写崩就起不来。
        """
        try:
            self._learned = load_all_learned(self.config_path)
        except Exception as exc:
            logger.warning("读取群聊学习结果失败，本轮按未学习处理：%s", exc)
            self._learned = {}
        try:
            self._learned_style = load_universal_style(self.config_path)
        except Exception as exc:
            logger.warning("读取通用说话风格失败，本轮按未学习处理：%s", exc)
            self._learned_style = {}

    def _global_style_config(self) -> dict:
        """全局生效的说话风格配置：配置里的默认值 + 学到的通用数值。

        学到的数值是全群共用的一份，覆盖配置里的同名字段；没学到的字段
        （比如幽默度、句号习惯）继续用配置。人格提示词是另一条链路，
        两边互不影响。
        """
        base = (self.config.get("personality", {}) or {}).get("speaking_style", {}) or {}
        base = dict(base) if isinstance(base, dict) else {}
        learned = getattr(self, "_learned_style", None) or {}
        if isinstance(learned, dict) and learned:
            base.update(learned)
        return base

    def _group_flavor_for(self, group_id: str | None) -> dict:
        """取该群学到的称呼 / 口头禅 / 梗，用来补一句提示词。

        只影响「怎么说」，不参与人格自述 —— 学到的永远进不了
        ``build_persona_prompt()``。
        """
        if not group_id:
            return {}
        learned = (self._learned or {}).get(str(group_id)) or {}
        flavor = learned.get("flavor") or {}
        if not isinstance(flavor, dict):
            return {}
        result = {}
        for key in ("bot_nicknames", "catchphrases", "memes"):
            values = [
                str(item).strip()
                for item in (flavor.get(key) or [])
                if str(item).strip()
            ]
            if key == "catchphrases":
                # 老文件里可能留着"你好""哈哈"这类零区分度的词，注入前再洗一遍。
                values = filter_catchphrases(values)
            if values:
                result[key] = values
        return result

    def _bot_known_names(self) -> list[str]:
        """Bot 本来就被叫的名字（人格名 + 昵称 + 配置里的 bot 名）。"""
        names: list[str] = []
        try:
            if self.personality:
                for value in (
                    getattr(self.personality, "name", ""),
                    getattr(self.personality, "nickname", ""),
                ):
                    value = str(value or "").strip()
                    if value:
                        names.append(value)
        except Exception:
            pass
        bot_config = self.config.get("bot", {}) or {}
        if isinstance(bot_config, dict):
            for key in ("name", "nickname"):
                value = str(bot_config.get(key) or "").strip()
                if value:
                    names.append(value)
        return list(dict.fromkeys(names))

    def _refresh_personality_runtime(self) -> None:
        """热更新人格提示词和说话风格，但保留情绪/注意力等会话状态。"""
        personality_config = self.config.get("personality", {}) or {}
        self.personality = Personality.from_dict(personality_config)

        # 先重读学习结果：刚学到的通用风格要立刻反映到 speaking_style_manager，
        # 否则学到新数值这一轮不生效，得等下次重启。
        self._reload_learned()
        # 说话风格的数值来自配置 + 通用学习结果，不来自人格提示词。
        speaking_style = SpeakingStyle.from_dict(self._global_style_config())
        if self.speaking_style_manager is None:
            self.speaking_style_manager = SpeakingStyleManager(speaking_style)
        else:
            self.speaking_style_manager.style = speaking_style
            self.speaking_style_manager.emoji_set = []

        if self.conversation_floor_manager:
            direct_limit = speaking_style.direct_max_reply_length
            if direct_limit is None:
                direct_limit = speaking_style.max_reply_length
            try:
                self.conversation_floor_manager.direct_answer_max_chars = max(
                    1, int(direct_limit)
                )
            except (TypeError, ValueError):
                self.conversation_floor_manager.direct_answer_max_chars = 80

        if self.reply_generator:
            self.reply_generator.personality_prompt = self.personality.build_persona_prompt()
            self.reply_generator.style_manager = self.speaking_style_manager
            self.reply_generator.bot_name = self.personality.name
            self.reply_generator.taboo_topics = [
                str(topic).strip()
                for topic in (self.personality.taboo_topics or [])
                if str(topic).strip()
            ]

        # 全局人格改动后，分群变体要按新基线重建
        self._build_group_personas()

    def _init_social(self) -> None:
        """初始化社交感知"""
        speaking_config = self.config.get("speaking", {})
        attention_config = self.config.get("attention", {})
        emotion_config = self.config.get("emotion", {})
        fatigue_config = self.config.get("fatigue", {})
        floor_config = self.config.get("conversation_floor", {})
        typing_config = self.config.get("typing_style", {})
        cooldown_config = self.config.get("cooldown", {})

        bot_nickname = self.personality.name
        trigger_keywords = speaking_config.get("trigger_keywords", [])

        # 触发检测器
        self.trigger_detector = TriggerDetector(
            bot_nickname=bot_nickname,
            nicknames=[self.personality.nickname],
            trigger_keywords=trigger_keywords
        )

        # 注意力管理器
        self.attention_manager = AttentionManager(
            enabled=attention_config.get("enabled", True),
            initial_attention=attention_config.get("initial_attention", 0.5),
            decay_halflife=attention_config.get("attention_decay_halflife", 300),
            boost_step=attention_config.get("attention_boost_step", 0.4),
            decrease_step=attention_config.get("attention_decrease_step", 0.1),
            decrease_threshold=attention_config.get("attention_decrease_threshold", 0.3),
            max_tracked_users=attention_config.get("max_tracked_users", 10),
            enable_spillover=attention_config.get("enable_spillover", True),
            spillover_ratio=attention_config.get("spillover_ratio", 0.35),
            spillover_halflife=attention_config.get("spillover_decay_halflife", 90),
            spillover_min_trigger=attention_config.get("attention_spillover_min_trigger", 0.4),
        )

        # 注意力关键词检测器
        self.attention_keywords_detector = AttentionKeywordsDetector(
            positive_keywords=attention_config.get("attention_keywords", []),
            negative_keywords=emotion_config.get("negative_keywords", []),
        )

        # 疲劳管理器
        self.fatigue_manager = FatigueManager(
            enabled=fatigue_config.get("enabled", True),
            reset_threshold=fatigue_config.get("reset_threshold", 300),
            threshold_light=fatigue_config.get("threshold_light", 3),
            threshold_medium=fatigue_config.get("threshold_medium", 5),
            threshold_heavy=fatigue_config.get("threshold_heavy", 8),
            decrease_light=fatigue_config.get("decrease_light", 0.1),
            decrease_medium=fatigue_config.get("decrease_medium", 0.2),
            decrease_heavy=fatigue_config.get("decrease_heavy", 0.35),
            closing_probability=fatigue_config.get("closing_probability", 0.3),
            cooldown_enabled=cooldown_config.get("enabled", True),
            cooldown_max_duration=cooldown_config.get("max_duration", 60),
            cooldown_trigger_threshold=cooldown_config.get("trigger_threshold", 0.3),
            cooldown_attention_decrease=cooldown_config.get("attention_decrease", 0.2),
        )

        # 社交感知管理器
        self.social_awareness = SocialAwarenessManager(
            bot_nickname=bot_nickname,
            interested_topics=self.personality.interested_topics,
            bored_topics=self.personality.bored_topics,
            taboo_topics=self.personality.taboo_topics,
        )
        self.session_awareness = SessionAwareness()

        # 群聊发言权：判断谁在和谁说话、当前插嘴成本以及候选行为。
        personality_style_config = (
            self.config.get("personality", {}).get("speaking_style", {}) or {}
        )
        self.conversation_floor_manager = ConversationFloorManager(
            active_window_seconds=floor_config.get("active_window_seconds", 45),
            burst_window_seconds=floor_config.get("burst_window_seconds", 12),
            burst_message_threshold=floor_config.get("burst_message_threshold", 4),
            topic_shift_threshold=floor_config.get("topic_shift_threshold", 0.12),
            settle_window_seconds=floor_config.get("settle_window_seconds", 0.7),
            settle_max_seconds=floor_config.get("settle_max_seconds", 2.4),
            other_target_context_seconds=floor_config.get(
                "other_target_context_seconds", 900
            ),
            direct_answer_max_chars=personality_style_config.get(
                "direct_max_reply_length", 80
            ),
        )

        # 发言决策器
        self.speaking_decider = EnhancedSpeakingDecider(
            base_probability=speaking_config.get("base_probability", 0.02),
            after_reply_probability=speaking_config.get("after_reply_probability", 0.8),
            probability_duration=speaking_config.get("probability_duration", 120),
            extraversion=self.personality.traits.get("extraversion", 0.5),
            neuroticism=self.personality.traits.get("neuroticism", 0.3),
            attention_manager=self.attention_manager,
            attention_keywords_detector=self.attention_keywords_detector,
            fatigue_manager=self.fatigue_manager,
            trigger_keywords=trigger_keywords,
            command_prefixes=speaking_config.get("command_prefixes", ["/", "!", "#"]),
        )

        # 每条群消息先做一次轻量的目标/接话意图判断。互聊由判断器否决；
        # 面向全群的闲聊仍由随机发言概率负责拟人化节奏，判断器不再独自
        # 决定“没点名就不许说话”。
        self._configure_conversation_judge()

    def _configure_conversation_judge(self) -> None:
        """按当前配置创建目标判断器。

        这个组件是无状态的，热更新时直接替换实例即可；正在执行的旧请求仍
        会持有旧实例，不会因为 Web 保存配置而被中途改写。
        """
        judge_config = self.config.get("conversation_judge", {}) or {}
        routes = self.config.get("llm_routing", {}) or {}
        if not isinstance(routes, dict):
            routes = {}
        # 新的功能路由优先；保留 conversation_judge.provider_id 作为旧配置兼容入口。
        routed_judge_provider = self._get_routed_provider("conversation_judge")
        legacy_judge_provider_id = str(judge_config.get("provider_id") or "").strip()
        judge_provider_id = (
            str(routes.get("conversation_judge") or "").strip()
            or legacy_judge_provider_id
            or self.active_provider_id
            or ""
        )
        judge_provider = routed_judge_provider or self.llm_providers.get(
            legacy_judge_provider_id
        )
        if judge_provider is None:
            judge_provider = self.get_active_provider()
        # 目标判断自己也是一个功能点：消耗要单独记，不能混进回复复核里。
        # 后面两个角色拿它当回退时，套壳逻辑会先剥壳再按各自功能点重新套。
        judge_provider = self._tagged_provider(judge_provider, "conversation_judge")
        review_provider = self._get_provider_for_role(
            "reply_review", fallback=judge_provider
        )
        meme_review_provider = self._get_provider_for_role(
            "meme_review", fallback=review_provider
        )
        review_provider_id = str(routes.get("reply_review") or "").strip() or judge_provider_id or "active"
        meme_review_provider_id = str(routes.get("meme_review") or "").strip() or review_provider_id
        self.conversation_judge = ConversationJudge(
            provider=judge_provider,
            review_provider=review_provider,
            meme_review_provider=meme_review_provider,
            bot_id=str(self.config.get("qq", {}).get("self_id", "") or ""),
            bot_name=self.personality.name,
            enabled=judge_config.get("enabled", True),
            timeout=judge_config.get("timeout", 8.0),
            max_tokens=judge_config.get("max_tokens", 220),
            context_messages=judge_config.get("context_messages", 16),
        )
        logger.info(
            "✓ 群聊意图链路：启用=%s，判断=%s，回复复核=%s，表情复核=%s，超时=%.1f秒",
            self.conversation_judge.enabled,
            judge_provider_id or "active",
            review_provider_id,
            meme_review_provider_id,
            self.conversation_judge.timeout,
        )

    def _init_reply_generator(self) -> None:
        """初始化回复生成器"""
        thinking_config = self.config.get("thinking", {})

        self.thinking_delay = ThinkingDelay(
            base_delay=thinking_config.get("base_delay", 2.0),
            min_delay=thinking_config.get("random_delay", {}).get("min", 0.5),
            max_delay=thinking_config.get("random_delay", {}).get("max", 10.0)
        )

        self.response_filter = ResponseFilter()

        # 检索判断器（LLM 判断要不要查资料）。普通闲聊仍走主 LLM，零回归。
        tool_llm = self._init_search_judge_llm()

        self.reply_generator = ReplyGenerator(
            llm_provider=self._get_provider_for_role("reply"),
            fallback_llm_provider=self._reply_fallback_provider(),
            personality_prompt=self.personality.build_persona_prompt(),
            speaking_style_manager=self.speaking_style_manager,
            tool_llm_provider=tool_llm,
            bot_name=self.personality.name,
            taboo_topics=self.personality.taboo_topics,
            meme_manager=self.meme_manager,
            knowledge_store=self.memory_storage,
            usage_collector=self.token_usage,
        )
        # 回退是否真的挂上了要能从启动日志一眼看出来，否则线上只能靠翻
        # generator 的 [回退] 日志反推。
        if self.reply_generator.fallback_llm is not None:
            logger.info(
                "✓ 回复备用模型：主=%s，备用=%s（主模型调用失败时自动切换）",
                getattr(self.reply_generator.llm, "model", "") or "?",
                getattr(self.reply_generator.fallback_llm, "model", "") or "?",
            )
        else:
            logger.info(
                "✓ 回复备用模型：未启用（reply 未路由到其他 Provider）"
            )

    def _init_search_judge_llm(self):
        """初始化检索判断器用的 LLM（可选）。

        外部搜索后端（博查 / 豆包）已下线：联网一律走主模型的服务端 web_search
        工具。这里只决定「要不要检索」的判断器和「带资料生成」用哪个模型：
        只认 llm_routing.search 显式路由；没配就复用主 LLM（返回 None）。
        """
        tool_llm = None
        routed_search_provider = self._get_routed_provider("search")
        if routed_search_provider is not None:
            tool_llm = self._tagged_provider(routed_search_provider, "search")
            routes = self.config.get("llm_routing", {}) or {}
            if not isinstance(routes, dict):
                routes = {}
            logger.info(
                "✓ 检索判断语言模型：复用 Provider「%s」/%s",
                routes.get("search"),
                getattr(tool_llm, "model", ""),
            )
        return tool_llm

    def _init_vision_provider(self) -> Optional[Any]:
        """初始化视觉模型 Provider（图片→文字描述）。未启用/失败返回 None，不阻断启动。"""
        image_config = self.config.get("image", {}) or {}
        rich_media_image = (self.config.get("rich_media", {}) or {}).get("image", {}) or {}
        image_config = {**rich_media_image, **image_config}
        if isinstance(rich_media_image.get("vision"), dict) and isinstance(
            image_config.get("vision"), dict
        ):
            image_config["vision"] = {
                **rich_media_image["vision"],
                **image_config["vision"],
            }
        vision_config = dict(image_config.get("vision", {}) or {})
        primary = (self.config.get("llm") or {}).get("primary") or {}
        # 视觉密钥/地址没单独配时，直接复用主对话模型（MiniMax-M3 本身能看图）。
        if not str(vision_config.get("api_key") or "").strip() or str(
            vision_config.get("api_key") or ""
        ).startswith("*"):
            vision_config["api_key"] = primary.get("api_key", "")
        if not str(vision_config.get("base_url") or "").strip():
            vision_config["base_url"] = primary.get("base_url") or (
                MINIMAX_OPENAI_BASE_URL
            )
        if not str(vision_config.get("model") or "").strip():
            vision_config["model"] = primary.get("model") or "MiniMax-M3"
        if not str(vision_config.get("provider_type") or "").strip():
            vision_config["provider_type"] = primary.get("provider_type") or "openai_compatible"
        vision_config = _normalize_llm_provider_config(vision_config)
        if vision_config.get("enabled") is False:
            return None
        routed_vision_provider = self._get_routed_provider("vision")
        if routed_vision_provider is not None:
            routes = self.config.get("llm_routing", {}) or {}
            if not isinstance(routes, dict):
                routes = {}
            logger.info(
                "✓ 视觉模型：复用功能路由 Provider「%s」/%s",
                routes.get("vision"),
                getattr(routed_vision_provider, "model", ""),
            )
            return self._tagged_provider(routed_vision_provider, "vision")
        if not str(vision_config.get("api_key") or "").strip():
            logger.warning("视觉模型没有密钥，图片无法转成描述")
            return None
        try:
            provider = create_provider(
                vision_config.get("provider_type", "openai_compatible"),
                {
                    "provider_type": vision_config.get("provider_type", "openai_compatible"),
                    "api_key": vision_config.get("api_key", ""),
                    "base_url": vision_config.get(
                        "base_url", MINIMAX_OPENAI_BASE_URL
                    ),
                    "model": vision_config.get("model", "MiniMax-M3"),
                    "timeout": vision_config.get("timeout", 60),
                    "temperature": vision_config.get("temperature", 0.4),
                    "max_tokens": 300,
                },
            )
            logger.info(
                f"✓ 视觉模型提供商：地址={vision_config.get('base_url')}，"
                f"模型={vision_config.get('model')}"
            )
            return self._tagged_provider(provider, "vision")
        except Exception as e:
            logger.error(f"✗ 初始化视觉模型提供商失败：{e}")
            return None

    def _get_rich_media_config(self) -> dict:
        """合并兼容的 rich_media/image 配置，供启动和热更新共用。"""
        qq_config = self.config.get("qq", {}) or {}
        rich_media_config = dict(
            self.config.get("rich_media", qq_config.get("rich_media", {})) or {}
        )
        image_config = self.config.get("image", {}) or {}
        if image_config:
            merged_image = {**rich_media_config.get("image", {}), **image_config}
            base_vision = rich_media_config.get("image", {}).get("vision", {})
            override_vision = image_config.get("vision", {})
            if isinstance(base_vision, dict) and isinstance(override_vision, dict):
                merged_image["vision"] = {**base_vision, **override_vision}
            rich_media_config["image"] = merged_image
        return rich_media_config

    def _init_qq_adapter(self) -> None:
        """初始化 QQ 适配器。

        ``qq.platform`` 决定走哪条通道：

        * ``napcat``（默认）：登录 QQ 号 + OneBot v11 协议；
        * ``official``：QQ 开放平台官方机器人，只用 AppID/AppSecret，不登录
          任何 QQ 号，因此不存在账号掉线。

        两条通道对外接口一致，上层业务代码不用区分。
        """
        qq_config = self.config.get("qq", {}) or {}
        rich_media_config = self._get_rich_media_config()
        adapter_config = {
            **qq_config,
            "rich_media": rich_media_config,
        }
        platform = str(qq_config.get("platform", "napcat") or "napcat").strip().lower()
        if platform in ("official", "qqbot", "open"):
            self.qq_adapter = OfficialQQAdapter(
                config=adapter_config,
                on_message=self._handle_message,
                on_notice=self._handle_notice,
                vision_provider=self._init_vision_provider(),
            )
            logger.info("✓ QQ 通道：官方开放平台（不登录 QQ 号，无掉线问题）")
        else:
            self.qq_adapter = QQAdapter(
                config=adapter_config,
                on_message=self._handle_message,
                on_notice=self._handle_notice,
                vision_provider=self._init_vision_provider(),
            )
            logger.info("✓ QQ 通道：NapCat / OneBot v11")
        self._init_poke_responder()

    def _init_poke_responder(self) -> None:
        """初始化戳一戳响应器。"""
        qq_config = self.config.get("qq", {}) or {}
        poke_config = qq_config.get("poke", {}) or {}
        persona = ""
        try:
            persona = self.personality.build_persona_prompt()
        except Exception:
            persona = ""
        # 官方通道没有戳一戳接口（适配器 supports_poke=False）。不注册回戳
        # 回调，响应器就会彻底跳过出站戳 —— 既不会每条群消息白掷一次骰子，
        # 也不会刷「不支持戳一戳」的日志。
        supports_poke = bool(getattr(getattr(self, "qq_adapter", None), "supports_poke", True))
        self.poke_responder = PokeResponder(
            poke_config,
            self_id=str(qq_config.get("self_id") or ""),
            provider=self._get_provider_for_role("reply"),
            persona=persona,
            send_text=self._send_poke_text,
            send_poke=self._send_poke_action if supports_poke else None,
        )
        logger.info(
            "✓ 戳一戳：启用=%s，回话=%s（LLM=%s），回戳=%s，冷却=%.0f秒",
            self.poke_responder.config.enabled,
            self.poke_responder.config.reply,
            self.poke_responder.config.use_llm,
            "支持" if supports_poke else "不支持（当前通道无此接口）",
            self.poke_responder.config.cooldown_seconds,
        )

    async def _handle_notice(self, data: dict) -> None:
        """处理 NapCat 推的通知事件（目前只关心戳一戳）。"""
        poke_responder = getattr(self, "poke_responder", None)
        if not poke_responder:
            return
        try:
            result = await poke_responder.handle(data)
        except Exception as exc:
            logger.warning("处理通知事件失败：%s", exc)
            return
        try:
            await self._record_poke_context(result)
        except Exception as exc:
            logger.warning("记录戳一戳上下文失败：%s", exc)

    # 这些跳过原因代表"这次戳不算数"，不写进上下文。
    _POKE_SKIPS_NOT_RECORDED = {
        "disabled",
        "not_me",
        "self_poke",
        "group_disabled",
        "private_disabled",
    }

    async def _record_poke_context(self, result: dict) -> None:
        """把一次戳一戳写进会话上下文，并落库。

        戳一戳本身是对话的一部分（"他刚戳了我"），对模型是有意义的上下文；
        连同 bot 自己那句回应一起进窗口，后面聊到时模型才知道发生过什么。

        同时写进 SQLite 的 episodic 记忆：重启后 ``_restore_recent_context``
        会把这段戳一戳捞回窗口，不然重启一次这段互动就凭空消失了。
        **窗口里有的，库里也必须有** —— 否则重启后会只剩半截对话
        （有戳没回应，或有回应没戳）。

        刻意不碰 ``_session_message_versions``：那是给"这条消息是否已被后续
        群消息覆盖"用的版本号，戳一戳插一脚会让在途的目标判断全部作废。
        """
        if not isinstance(result, dict):
            return
        skipped = str(result.get("skipped") or "")
        if skipped and skipped in self._POKE_SKIPS_NOT_RECORDED:
            return
        session_id = str(result.get("session_id") or "").strip()
        poker_id = str(result.get("poker_id") or "").strip()
        if not session_id or not poker_id:
            return
        context_manager = getattr(self, "context_manager", None)
        if context_manager is None:
            return

        personality = getattr(self, "personality", None)
        bot_name = str(getattr(personality, "name", "") or "爱丽丝")
        sender_name = await self._resolve_poke_sender_name(
            session_id,
            poker_id,
            str(result.get("group_id") or ""),
        )
        display_name = sender_name or poker_id
        poke_text = f"戳了戳{bot_name}"
        poke_message_id = f"poke-{time.time_ns()}"
        context_manager.add_message(
            session_id=session_id,
            sender_id=poker_id,
            sender_name=display_name,
            content=poke_text,
            is_bot=False,
            message_id=poke_message_id,
            directed_to_bot=True,
        )
        self._store_poke_memory(
            session_id=session_id,
            sender_id=poker_id,
            sender_name=display_name,
            content=poke_text,
            message_id=poke_message_id,
        )
        reply = str(result.get("reply") or "").strip()
        if reply and result.get("reply_sent"):
            bot_config = getattr(self, "config", {}) or {}
            self_id = str((bot_config.get("qq", {}) or {}).get("self_id", ""))
            reply_message_id = f"poke-reply-{time.time_ns()}"
            context_manager.add_message(
                session_id=session_id,
                sender_id=self_id,
                sender_name=bot_name,
                content=reply,
                is_bot=True,
                message_id=reply_message_id,
                reply_to_qq=poker_id,
            )
            self._store_poke_memory(
                session_id=session_id,
                sender_id=self_id,
                sender_name=bot_name,
                content=reply,
                message_id=reply_message_id,
                is_bot=True,
                reply_to_qq=poker_id,
            )
        logger.info(
            "[戳一戳] 已写入上下文：会话=%s 戳的人=%s 显示名=%s 回应=%s",
            session_id,
            poker_id,
            sender_name or poker_id,
            reply if reply and result.get("reply_sent") else "（无）",
        )

    def _store_poke_memory(
        self,
        session_id: str,
        sender_id: str,
        sender_name: str,
        content: str,
        message_id: str,
        *,
        is_bot: bool = False,
        reply_to_qq: str = "",
    ) -> None:
        """把戳一戳（或 bot 对戳一戳的回应）写进 SQLite 情景记忆。

        只写 episodic（会话消息）：重启后 ``_restore_recent_context`` 按
        ``meaningful`` 标记把它捞回上下文窗口，戳一戳这段互动不会因为
        重启而消失。

        刻意不走 ``_store_long_term_memory``：那条链路是给"用户说过的话"做
        重要性筛选、抽用户画像的，戳一戳不是画像素材，也不该被当成长线记忆
        反复召回。同样不进群日报流水 —— 日报统计的是群友发言，戳一戳不是
        发言，混进去会歪曲群活跃度。
        """
        if not getattr(self, "long_term_memory_enabled", True):
            return
        storage = getattr(self, "memory_storage", None)
        if storage is None:
            return
        content = str(content or "").strip()
        if not content:
            return
        name = str(sender_name or "").strip() or sender_id
        memory = Memory(
            content=f"{name}：{content[:200]}",
            memory_type="episodic",
            importance=0.45 if is_bot else 0.5,
            source_session=session_id,
            metadata={
                "sender_id": sender_id,
                "sender_name": name,
                "is_bot": is_bot,
                "message_id": message_id,
                "reply_to_qq": reply_to_qq or None,
                # 戳一戳是明确的互动，对模型有实义，要参与重启后的窗口恢复
                "directed_to_bot": not is_bot,
                "meaningful": True,
                "poke": True,
            },
        )

        async def _save():
            try:
                await storage.store(memory)
            except Exception as exc:
                logger.debug("保存戳一戳记忆失败：%s", exc)

        coro = _save()
        try:
            self._track_memory_task(coro)
        except RuntimeError:
            # 没有运行中的事件循环（极少见），放弃这次落库。
            coro.close()
            return

    async def _resolve_poke_sender_name(
        self,
        session_id: str,
        user_id: str,
        group_id: str = "",
    ) -> str:
        """给戳一戳找一个显示名。

        戳一戳事件里只有 QQ 号。先从最近上下文窗口按 QQ 号反查（零网络开销，
        窗口里通常有他刚说过话）；查不到再问 NapCat 要群名片；还查不到就空着，
        由调用方退化成 QQ 号。
        """
        context_manager = getattr(self, "context_manager", None)
        if context_manager is not None:
            try:
                window = context_manager.get_window(session_id)
            except Exception:
                window = None
            if window is not None:
                for msg in reversed(window.get_recent(50)):
                    if msg.is_bot:
                        continue
                    if str(msg.sender_id or "") != str(user_id):
                        continue
                    if msg.sender_name:
                        return str(msg.sender_name)
        adapter = getattr(self, "qq_adapter", None)
        if adapter is not None and group_id:
            try:
                return str(await adapter.get_member_display_name(group_id, user_id) or "")
            except Exception as exc:
                logger.debug("查戳一戳发起人昵称失败：%s", exc)
        return ""

    def _poke_task_set(self) -> set:
        """取主动戳的后台任务集合；测试用 __new__ 造对象时可能还没有，惰性建一个。"""
        tasks = getattr(self, "_poke_tasks", None)
        if tasks is None:
            tasks = set()
            self._poke_tasks = tasks
        return tasks

    def _schedule_proactive_poke(self, message: Message) -> None:
        """掷骰子决定要不要主动戳一下刚才说话的人。

        群里每条消息都算，不要求 bot 参与这条消息；私聊不主动戳
        （一对一聊天里戳人很突兀，只有被戳才回戳）。
        """
        # 通道没有戳一戳接口时直接跳过，别白掷骰子、白起后台任务。
        # 注意用 getattr 兜底：测试里会用 __new__ 造对象，那时可能还没有适配器。
        adapter = getattr(self, "qq_adapter", None)
        if not getattr(adapter, "supports_poke", True):
            return
        poke_responder = getattr(self, "poke_responder", None)
        if poke_responder is None:
            return
        sender_id = str(message.sender_id or "").strip()
        if not sender_id:
            return
        session_id = message.session_id
        try:
            task = asyncio.create_task(
                poke_responder.maybe_poke(session_id, sender_id)
            )
        except RuntimeError:
            # 没有运行中的事件循环（极少见），放弃这次主动戳。
            return
        tasks = self._poke_task_set()
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _send_poke_text(self, session_id: str, text: str) -> bool:
        """戳一戳后的回应：直接发一条普通消息，不走完整回复链路。"""
        if not self.qq_adapter:
            return False
        return await self.qq_adapter.send_message(session_id, text)

    async def _send_poke_action(self, session_id: str, target_id: str) -> bool:
        """戳回去。"""
        if not self.qq_adapter:
            return False
        return await self.qq_adapter.poke(session_id, target_id)

    def apply_runtime_config(self) -> None:
        """重新读取 Web 配置并热更新可安全替换的运行组件。"""
        self._load_config()
        # 群聊日报配置要能热生效：面板改「发送格式」不用重启容器。
        self._load_group_analysis_config(self.config.get("memory", {}) or {})
        self._refresh_personality_runtime()
        self._init_llm()

        poke_responder = getattr(self, "poke_responder", None)
        if poke_responder:
            poke_responder.provider = self._get_provider_for_role("reply")

        if self.reply_generator:
            self.reply_generator.llm = self._get_provider_for_role("reply")
            # 备用 Provider 也要跟着路由变：热更新把 reply 切到/切回中转时，
            # 不回退目标就会指向同一个实例（等于没配）或指向已经不该用的模型。
            self.reply_generator.fallback_llm = self._reply_fallback_provider()
            self.reply_generator.tool_llm = self._init_search_judge_llm()
            self.reply_generator.usage_collector = self.token_usage

        # 目标/接话判断也使用独立 provider 配置；否则 Web 切换 provider、
        # 超时或开关后，当前进程仍会继续使用启动时的旧判断器。
        self._configure_conversation_judge()

        if self.meme_manager:
            self.meme_manager.update_config(self.config.get("meme_manager", {}))

        if self.qq_adapter:
            qq_config = self.config.get("qq", {}) or {}
            rich_media_config = self._get_rich_media_config()
            self.qq_adapter.config = {
                **qq_config,
                "rich_media": rich_media_config,
            }
            self.qq_adapter.self_id = qq_config.get("self_id", "")
            if isinstance(self.qq_adapter, QQAdapter):
                # 官方通道的 Access Token 由适配器自己按需刷新，不能拿配置里
                # 的旧字段去覆盖它。
                self.qq_adapter.access_token = qq_config.get("access_token", "")
            self.qq_adapter.rich_media_enricher = RichMediaEnricher(
                rich_media_config,
                self.qq_adapter.call_api,
                vision_provider=self._init_vision_provider(),
            )
        logger.info("✓ Web 配置已热更新（正在进行的请求继续使用旧实例）")

    async def _handle_message(self, message: Message) -> None:
        """按顺序编排消息入库、参与决策和后台回复调度。"""
        if self._is_stale_backlog(message):
            return
        state = await self._ingest_message(message)
        if state is None:
            return

        decision = await self._decide_incoming_message(message, state)
        if decision is None:
            return

        self._schedule_reply_task(message, decision)

    def _is_stale_backlog(self, message: Message) -> bool:
        """判断这条消息是不是「掉线恢复后倒灌的陈旧积压」。

        NapCat 在 QQ 重新登录后会把离线期间的消息一次性推过来。逐条处理
        既没有意义（那些对话早就过去了），也会在短时间内制造密集的收发行为，
        正是 QQ 风控盯上的形态。所以按消息自带的时间戳直接丢弃。

        明确 @ 机器人 / 回复机器人的消息放宽到 directed_max_age_seconds：
        掉线后不久被点名，仍然值得回应。
        """
        config = getattr(self, "_freshness_config", {}) or {}
        if not config.get("enabled", True):
            return False
        timestamp = getattr(message, "timestamp", None)
        if not timestamp:
            # 没有时间戳就不猜（模拟事件、测试替身等），宁可不过滤。
            return False
        try:
            age = time.time() - float(timestamp)
        except (TypeError, ValueError):
            return False
        if age < 0:
            # 客户端时钟略快，不当成异常，放行。
            age = 0.0
        self_id = str((self.config.get("qq", {}) or {}).get("self_id", "") or "")
        directed = bool(getattr(message, "mentioned_me", False)) or (
            bool(message.reply_to_qq)
            and bool(self_id)
            and str(message.reply_to_qq) == self_id
        )
        if message.message_type == "private":
            limit = float(config.get("private_max_age_seconds", 3600))
        elif directed:
            limit = float(config.get("directed_max_age_seconds", 1800))
        else:
            limit = float(config.get("group_max_age_seconds", 300))
        if age <= limit:
            return False
        self._stale_backlog_count = int(getattr(self, "_stale_backlog_count", 0)) + 1
        logger.info(
            "[积压丢弃] 消息已过去 %.0f 秒（上限 %.0f 秒），本轮不处理：%s",
            age,
            limit,
            message.message_id or message.sender_id,
        )
        return True

    async def _ingest_message(
        self, message: Message
    ) -> _MessageFlowState | None:
        """准备消息并立即写入会话上下文，供后续判断和生成使用。"""

        session_id = message.session_id
        group_config = (
            self.config.get("groups", {}).get(str(message.group_id), {})
            if message.message_type == "group"
            else {}
        )
        if message.message_type == "group" and group_config.get("enabled") is False:
            logger.debug("群 %s 已在 Web 配置中停用", message.group_id)
            return

        # 宽版主动戳：群里每条消息都参与掷骰子，不管 bot 参不参与这条消息。
        # 判定放在摄入的最前面 —— 越早越不打扰后面的决策链，也不依赖
        # "要不要说话"的任何结论。掷骰子放到后台任务，不给消息处理加延迟。
        if message.message_type == "group":
            self._schedule_proactive_poke(message)

        # 普通插话只对触发它的那一轮有效。新群消息一到就撤掉仍在等待或
        # 生成中的非定向草稿，让新消息自己的目标判断决定要不要说话；否则
        # 旧草稿可能把新消息当成目标，尤其在两轮目标判断结果不一致时。
        self._cancel_pending_group_interjection(message)

        # 富媒体增强只依据最外层文字和结构化指向判断。转发/卡片内部即使含有
        # bot 昵称、@ 或问题，也不能把一条普通分享误判为“对 bot 说”。
        is_reply_to_bot = self._is_reply_to_bot(message)
        continuing = self._is_continuing_conversation(message)
        rich_probe = SocialContext(
            message_content=(
                message.outer_text if message.segments else message.content
            ),
            mentioned_me=message.mentioned_me,
            reply_to_me=is_reply_to_bot,
        )
        rich_trigger = self.trigger_detector.detect(rich_probe)
        rich_reasons = rich_trigger.get("reasons", [])
        # 富媒体增强要知道“可能是对 Bot 说”还是普通分享，但这里的
        # continuing 只是旧规则线索，不能在动态目标判断前把消息定性。
        rich_directed = (
            message.message_type == "private"
            or message.mentioned_me
            or is_reply_to_bot
        )
        logger.info(f"[{message.group_id or '私聊'}] {message.sender_name}：{message.content[:50]}……")

        # === 1. 快速路径：状态更新 + 上下文记录（立即执行，bot 实时"看到"消息） ===
        # 私聊天然是对 bot 说；群聊则结合 @、引用/称呼和最近实际回复判断。
        directed_to_bot = (
            message.message_type == "private"
            or message.mentioned_me
            or is_reply_to_bot
        )
        recent_context_for_judgement = []
        ingest_lock = self._message_ingest_locks.setdefault(
            session_id, asyncio.Lock()
        )
        await ingest_lock.acquire()
        message_version = None
        archive_task = None
        try:
            # 进程重启后，先恢复该会话最近仍在上下文有效期内的 episodic 消息，
            # 再追加当前消息；这样首条消息不会让 Bot 突然失去刚才的对话。
            await self._restore_recent_context(
                session_id, current_message_id=message.message_id
            )

            # 疲劳/注意力更新。注意：注意力按 group_id 键控，私聊没有群号，
            # 用 session_id（private_xxx）作键，避免所有私聊共用同一个注意力桶。
            self.speaking_decider.on_message(
                session_id=session_id,
                group_id=message.group_id or message.session_id,
                user_id=message.sender_id,
                mentioned_bot=message.mentioned_me,
                is_reply_to_bot=is_reply_to_bot,
                is_directed_to_bot=directed_to_bot,
            )

            # 情感更新（@ 提升参与度）
            emotional_trigger = "mentioned" if message.mentioned_me else "normal_message"
            self.emotional_manager.trigger_event(session_id, emotional_trigger)
            # 只有明确对 bot 说的话才按夸奖/冒犯归因，避免把群友互聊误认成针对自己。
            if directed_to_bot:
                emotion_desc = self.emotional_manager.detect_and_apply_keywords(
                    session_id, message.content
                )
                if emotion_desc:
                    logger.debug(f"[情绪] {emotion_desc}")

            # 消息入上下文（关键：立即记录，慢路径构建提示词时能看到这条）
            self.context_manager.add_message(
                session_id=session_id,
                sender_id=message.sender_id,
                sender_name=message.sender_name,
                content=message.content,
                is_bot=False,
                message_id=message.message_id,
                reply_to_id=message.reply_to_id,
                reply_to_qq=message.reply_to_qq,
                quoted_content=message.quoted_content,
                mentioned_user_ids=message.mentioned_user_ids,
                directed_to_bot=directed_to_bot,
            )
            self._record_slang_occurrences_for_message(message, session_id)
            recent_context_for_judgement = self.context_manager.get_window(
                session_id
            ).get_recent(30)
            self._session_message_versions[session_id] = (
                self._session_message_versions.get(session_id, 0) + 1
            )
            message_version = self._session_message_versions[session_id]

            # 长期记忆（内部已异步后台执行）
            self._store_long_term_memory(message, session_id)

            # 群聊纪要：距上次总结的新消息达到固定条数 → 后台压缩成纪要存长期记忆
            self._maybe_schedule_digest(session_id)

            # 群日报单独保存完整群消息，不参与普通长期记忆筛选和召回。
            archive_task = self._store_group_analysis_message(message, session_id)

            # 记录媒体轨迹，供"连图整体识别"判断连续纯图片
            self._record_media_trail(message)
        except Exception as e:
            logger.error(f"快速消息处理路径出错：{e}", exc_info=True)
        finally:
            # 只锁到快速入库结束；动态判断和回复生成必须在锁外，后续消息
            # 才能继续进入上下文，供收尾窗口观察。
            ingest_lock.release()

        return _MessageFlowState(
            session_id=session_id,
            is_reply_to_bot=is_reply_to_bot,
            continuing=continuing,
            rich_trigger=rich_trigger,
            rich_reasons=rich_reasons,
            rich_directed=rich_directed,
            recent_context_for_judgement=recent_context_for_judgement,
            message_version=message_version,
            archive_task=archive_task,
        )

    # === 富媒体证据准备 ============================================
    # 视觉识别要十几秒。目标判断如果先跑，看到的只是「看不清画面」占位符，
    # 只能对着占位符猜画面内容（曾经把占位符当成"群友在吐槽图片糊"）。
    # 所以识别必须在判断之前完成。

    def _media_task_registries(
        self,
    ) -> tuple[dict[tuple[str, str], asyncio.Task], dict[tuple[str, str], asyncio.Task]]:
        """两个登记表：按 (会话, 消息) 和按 (会话, 发送者)。

        懒创建，测试里可能只预置了其中一个。
        """
        registry = getattr(self, "_media_tasks_by_message", None)
        if registry is None:
            registry = {}
            self._media_tasks_by_message = registry
        senders = getattr(self, "_media_tasks_by_sender", None)
        if senders is None:
            senders = {}
            self._media_tasks_by_sender = senders
        return registry, senders

    def _start_media_enrichment(
        self,
        message: Message,
        directed: bool,
        archive_task: asyncio.Task | None = None,
    ) -> asyncio.Task:
        """启动这条消息的富媒体增强，并登记起来供后续消息等待。"""
        task = asyncio.create_task(
            self._enrich_context_message(message, directed, archive_task=archive_task)
        )
        self._rich_media_tasks.add(task)
        task.add_done_callback(self._rich_media_tasks.discard)

        registry, senders = self._media_task_registries()
        message_key = (message.session_id, str(message.message_id or ""))
        registry[message_key] = task
        task.add_done_callback(
            lambda t, key=message_key: self._drop_media_task(registry, key, t)
        )

        sender_key = (message.session_id, str(message.sender_id or ""))
        if sender_key[1]:
            senders[sender_key] = task
            task.add_done_callback(
                lambda t, key=sender_key: self._drop_media_task(senders, key, t)
            )
        return task

    @staticmethod
    def _drop_media_task(
        registry: dict[tuple[str, str], asyncio.Task],
        key: tuple[str, str],
        task: asyncio.Task,
    ) -> None:
        """识别任务结束后从登记表移除；只移除属于自己的那一条。"""
        if registry.get(key) is task:
            registry.pop(key, None)

    def _pending_media_tasks_for(self, message: Message) -> list[asyncio.Task]:
        """这条消息可能依赖的、仍在识别中的媒体任务。

        两种情况：引用了一张还在识别的图；或者同一发送者紧接着发了文字
        追问（"这个技能怎么用？"）。后者必须等，否则追问会被当成没有
        上下文的独立消息。
        """
        tasks: list[asyncio.Task] = []
        registry, senders = self._media_task_registries()
        reply_to_id = str(getattr(message, "reply_to_id", "") or "").strip()
        if reply_to_id:
            task = registry.get((message.session_id, reply_to_id))
            if task is not None:
                tasks.append(task)
        sender_id = str(getattr(message, "sender_id", "") or "").strip()
        if sender_id:
            task = senders.get((message.session_id, sender_id))
            if task is not None and task not in tasks:
                tasks.append(task)
        return tasks

    @staticmethod
    async def _wait_media_task(task: asyncio.Task) -> None:
        """等识别任务完成。

        用 shield 包一层：识别任务是共享的（后续消息可能还在等它），
        外层被取消时不能把它一起取消掉。
        """
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _prepare_media_for_judgement(
        self,
        message: Message,
        state: _MessageFlowState,
    ) -> tuple[asyncio.Task | None, bool]:
        """目标判断前准备好富媒体证据。

        返回 (本条消息自己的识别任务, 是否等过媒体)。没有媒体时任务为 None。
        """
        task = None
        waited = False
        if getattr(message, "rich_type", ""):
            task = self._start_media_enrichment(
                message,
                state.rich_directed,
                archive_task=state.archive_task,
            )
        # 引用了正在识别的图、或同一发送者的追问：先等那边的识别结果。
        for pending in self._pending_media_tasks_for(message):
            if pending is task or pending.done():
                continue
            waited = True
            await self._wait_media_task(pending)
        if task is not None:
            waited = True
            await self._wait_media_task(task)
            self._forget_media_task(message, task)
        return task, waited

    def _forget_media_task(self, message: Message, task: asyncio.Task) -> None:
        """识别已完成，把本条消息从登记表里摘掉。"""
        registry, senders = self._media_task_registries()
        message_key = (message.session_id, str(message.message_id or ""))
        self._drop_media_task(registry, message_key, task)
        sender_key = (message.session_id, str(message.sender_id or ""))
        if sender_key[1]:
            self._drop_media_task(senders, sender_key, task)

    def _rich_media_describes(self, message: Message, directed: bool) -> bool:
        """当前配置下这条消息的图片会不会被视觉识别描述。"""
        enricher = getattr(
            getattr(self, "qq_adapter", None), "rich_media_enricher", None
        )
        if enricher is None:
            return False
        has_image = any(
            getattr(segment, "type", "") in ("image", "mface")
            for segment in (getattr(message, "segments", None) or [])
        )
        if not has_image:
            return False
        try:
            return bool(enricher.describes_images(directed))
        except Exception:
            return False

    async def _decide_incoming_message(
        self, message: Message, state: _MessageFlowState
    ) -> dict | None:
        """等待必要的合并窗口，判断消息目标并生成回复决策。"""
        session_id = state.session_id
        is_reply_to_bot = state.is_reply_to_bot
        continuing = state.continuing
        rich_trigger = state.rich_trigger
        rich_reasons = state.rich_reasons
        rich_directed = state.rich_directed
        recent_context_for_judgement = state.recent_context_for_judgement
        message_version = state.message_version
        # 普通群聊做短暂合并，只判断批次里的最新消息；前面的消息已经留在
        # recent_context 中供判断器理解。明确对 bot 的消息和强触发不等待。
        judge = getattr(self, "conversation_judge", None)
        judge_enabled = bool(
            getattr(judge, "enabled", False) and getattr(judge, "provider", None)
        )
        bypass_judge_batch = (
            message.message_type != "group"
            or message.mentioned_me
            or is_reply_to_bot
            or continuing
            or bool(rich_trigger.get("forced_trigger", False))
        )
        # 先把富媒体证据准备好再判断：判断器必须看到真实画面描述，而不是
        # 「看不清画面」占位符。识别耗时十几秒，这段时间和下面的合并窗口
        # 是并行的，不额外拉长总时长。
        content_before_media = message.content
        enrichment_task, media_evidence_ready = await self._prepare_media_for_judgement(
            message, state
        )
        if message.content != content_before_media:
            # 识别会原位改写上下文里的那条消息，刷新快照才能把新描述带给判断器。
            recent_context_for_judgement = self.context_manager.get_window(
                session_id
            ).get_recent(30)
        if judge_enabled and not bypass_judge_batch:
            batch_ready = await self._wait_for_conversation_judge_batch(
                session_id, message_version
            )
            if batch_ready:
                # 等待期间新消息也已立即写入上下文；刷新快照后再交给模型，
                # 避免只看见批次第一条消息。
                recent_context_for_judgement = self.context_manager.get_window(
                    session_id
                ).get_recent(30)
            else:
                logger.debug(
                    "[目标判断] 消息已并入更新的群聊批次，跳过旧消息：%s",
                    message.message_id or message.sender_id,
                )
        else:
            self._conversation_judge_batch_started_at.pop(session_id, None)

        # 目标和接话意图由独立的轻量模型动态判断。它只返回结构化结果，
        # 不生成回复；失败时由 _decide_reply 使用保守的旧逻辑回退。
        judge_lock = self._conversation_judge_locks.setdefault(
            session_id, asyncio.Lock()
        )
        async with judge_lock:
            # 非显式定向的旧消息不值得在队列里继续消耗一次 LLM 判断：后面
            # 的消息才是当前群聊状态。显式 @/引用 Bot 仍保留，避免用户的
            # 定向问题因为旁边新消息到达而被静默。
            # 带媒体的消息例外：它已经等完识别，延迟来自我们自己的视觉识别
            # 而不是群聊走远，判断器拿到的是最新上下文，会自己决定该不该接。
            explicit_directed = (
                message.message_type == "private"
                or message.mentioned_me
                or is_reply_to_bot
            )
            if (
                message.message_type == "group"
                and not explicit_directed
                and not media_evidence_ready
                and self._session_message_versions.get(session_id, 0)
                != message_version
            ):
                conversation_judgement = ConversationJudgeResult.unavailable(
                    "stale_message"
                )
                logger.info(
                    "[目标判断] 跳过已过期的普通消息：%s",
                    message.message_id or message.sender_id,
                )
            else:
                conversation_judgement = await self._judge_conversation_message(
                    message,
                    continuation_hint=continuing,
                    heuristic_reasons=rich_reasons,
                    recent_messages=recent_context_for_judgement,
                )
        if conversation_judgement.available:
            self.context_manager.update_message_analysis(
                session_id,
                message.message_id,
                directed_to_bot=(conversation_judgement.target == "bot"),
                target=conversation_judgement.target,
                intent=conversation_judgement.intent,
                confidence=conversation_judgement.confidence,
                reason=conversation_judgement.reason,
            )
            rich_directed = (
                rich_directed
                or (
                    conversation_judgement.target == "bot"
                    and conversation_judgement.should_reply
                )
            )

        # 富媒体增强已经在判断之前跑完了（见 _prepare_media_for_judgement）。
        # scope=directed 时，早期增强可能因为还没判定为定向而没识别，这里补跑。
        if (
            enrichment_task is not None
            and rich_directed
            and not state.rich_directed
            and message.content == content_before_media
            and self._rich_media_describes(message, rich_directed)
        ):
            enrichment_task = self._start_media_enrichment(
                message, rich_directed, archive_task=state.archive_task
            )

        # 表情自动收集放在富媒体增强之后：如果视觉识别已经给出简短描述，
        # 描述会一并写进素材元数据；整个过程独立于回复任务，不拖慢发言决策。
        if (
            self.meme_manager
            and self.meme_manager.auto_collect_enabled
            and any(
                getattr(segment, "type", "") in {"image", "mface"}
                for segment in (message.segments or [])
            )
        ):
            collect_task = asyncio.create_task(
                self._collect_meme_after_enrichment(message, enrichment_task)
            )
            self._meme_collect_tasks.add(collect_task)
            collect_task.add_done_callback(self._meme_collect_tasks.discard)

        # === 2. 发言决策（目标判断已完成，下面只做本地策略合并） ===
        decision = self._decide_reply(
            message,
            is_reply_to_bot,
            continuing,
            conversation_judgement=conversation_judgement,
        )
        if not decision:
            return
        decision["enrichment_task"] = enrichment_task
        # 这里必须记录“触发本次候选回复的那条消息”，不能记录判断完成时
        # 的最新消息。目标判断可能耗时数秒；如果期间又来了群消息，记录
        # latest 会让旧任务误以为自己仍然是最新候选，继续回答旧话题。
        decision["context_marker"] = self._context_marker_for_message(
            session_id, message
        )
        decision["explicit_directed"] = bool(
            message.message_type == "private"
            or message.mentioned_me
            or is_reply_to_bot
        )

        return decision

    def _schedule_reply_task(
        self, message: Message, decision: dict
    ) -> None:
        """按会话仲裁已有回复任务，再启动新的后台生成任务。"""
        session_id = message.session_id
        # === 3. 调度回复生成（后台任务，避免阻塞接收循环） ===
        current = self._reply_tasks.get(session_id)
        if current and not current.done():
            current_decision = self._reply_task_decisions.get(session_id) or {}
            current_explicit_directed = bool(
                current_decision.get("explicit_directed")
            )
            new_explicit_directed = bool(decision.get("explicit_directed"))
            if (
                new_explicit_directed
                or not current_explicit_directed
            ):
                # 只有显式 @/引用 Bot 的问题可以压住已有任务；隐式续话也
                # 必须给后来的群消息让位，避免旧上下文抢答最新话题。
                current.cancel()
                task = asyncio.create_task(
                    self._compose_and_send(message, decision)
                )
                self._reply_tasks[session_id] = task
                self._reply_task_decisions[session_id] = decision
            else:
                # 当前任务是显式定向回复，新消息没有显式指向 Bot，保留原问题。
                return
        else:
            task = asyncio.create_task(
                self._compose_and_send(message, decision)
            )
            self._reply_tasks[session_id] = task
            self._reply_task_decisions[session_id] = decision

    async def _wait_for_conversation_judge_batch(
        self,
        session_id: str,
        message_version: int,
    ) -> bool:
        """短暂合并普通群聊消息，并确保批次不会无限等待。

        每条消息仍会立即写入上下文。若等待期间有更新的消息到达，旧任务
        返回 False；最新任务沿用批次起始时间，安静一小段时间后判断最新消息。
        到达最长等待时间时则提前刷新，避免活跃群聊持续饿死判断器。
        """
        judge_config = self.config.get("conversation_judge", {}) or {}
        try:
            batch_window = float(judge_config.get("batch_window_seconds", 0.35))
        except (TypeError, ValueError):
            batch_window = 0.35
        try:
            max_batch_wait = float(judge_config.get("max_batch_wait_seconds", 1.5))
        except (TypeError, ValueError):
            max_batch_wait = 1.5

        # Web 配置可能手工编辑；限制上界，避免一次错误配置挂住收件任务。
        batch_window = max(0.0, min(batch_window, 3.0))
        max_batch_wait = max(batch_window, min(max_batch_wait, 5.0))

        now = time.monotonic()
        batch_started_at = self._conversation_judge_batch_started_at.get(session_id)
        if batch_started_at is None:
            batch_started_at = now
            self._conversation_judge_batch_started_at[session_id] = now
        elapsed = max(0.0, now - batch_started_at)
        delay = min(batch_window, max(0.0, max_batch_wait - elapsed))
        if delay > 0:
            await asyncio.sleep(delay)

        if self._session_message_versions.get(session_id) != message_version:
            return False

        self._conversation_judge_batch_started_at.pop(session_id, None)
        return True

    async def _collect_meme_after_enrichment(
        self,
        message: Message,
        enrichment_task: asyncio.Task | None = None,
    ) -> None:
        """等待图片增强完成后，把直接图片交给本地表情库。"""
        try:
            if enrichment_task:
                # 识别任务是共享的，收集任务被取消不能连带取消识别。
                await asyncio.shield(enrichment_task)
            if self.meme_manager and self.qq_adapter:
                items = await self.meme_manager.collect_message(message, self.qq_adapter)
                if items:
                    # 收集完立刻做看图分析 + 归类，别让素材长期停在「待整理」。
                    await self._categorize_meme_items(items)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("表情自动收集任务失败：%s", exc)

    def _meme_vision_provider(self) -> Optional[Any]:
        """表情包分析用的视觉 provider。

        优先用 llm_routing 里显式指定的 meme_analyze；没指定就复用已经
        配好的视觉 provider——那才是确定能看图的模型（主对话模型未必能看图）。
        """
        routed = self._get_routed_provider("meme_analyze")
        if routed is not None:
            return self._tagged_provider(routed, "meme_analyze")
        enricher = getattr(
            getattr(self, "qq_adapter", None), "rich_media_enricher", None
        )
        vision = getattr(enricher, "vision_provider", None)
        if vision is not None:
            return self._tagged_provider(vision, "meme_analyze")
        return self._tagged_provider(self._init_vision_provider(), "meme_analyze")

    def _meme_categorizer(self) -> Optional[MemeCategorizer]:
        """构造表情包归类器：视觉模型看图分析，文本模型选分类。"""
        manager = getattr(self, "meme_manager", None)
        if not manager or not manager.enabled:
            return None
        if not getattr(self, "_meme_categorize_enabled", True):
            return None
        vision = self._meme_vision_provider()
        text = self._get_provider_for_role("meme_categorize")
        if vision is None or text is None:
            return None
        categories = [
            str(item.get("name") or "").strip()
            for item in manager.categories()
            if str(item.get("name") or "").strip()
            and str(item.get("name") or "").strip() not in ("待整理", NON_MEME_TAG)
        ]
        if not categories:
            return None
        # 分类说明一起给模型，它才分得清「困倦」和「委屈」这类近义分类。
        descriptions = {
            str(item.get("name") or "").strip(): str(item.get("description") or "").strip()
            for item in manager.categories()
            if str(item.get("name") or "").strip()
        }
        return MemeCategorizer(vision, text, categories, category_descriptions=descriptions)

    async def _categorize_meme_items(self, items: list[dict]) -> int:
        """给表情包做看图分析 + 归类，返回成功归类的数量。

        失败（模型报错、返回不合规、分类名不在候选里）的素材保持「待整理」
        并保留「待归类」标记，由定时任务下一轮重试。
        """
        manager = getattr(self, "meme_manager", None)
        if not manager or not items:
            return 0
        categorizer = self._meme_categorizer()
        if categorizer is None:
            return 0
        done = 0
        for raw_item in items:
            item = raw_item or {}
            meme_id = str(item.get("id") or "").strip()
            if not meme_id:
                continue
            try:
                payload = manager.get_bytes(meme_id)
            except Exception as exc:
                logger.debug("读取表情包文件失败 %s：%s", meme_id[:10], exc)
                continue
            if not payload:
                continue
            content = payload[1]
            media_type = sniff_media_type(
                content, str(item.get("filename") or "")
            )
            try:
                result = await categorizer.process(content, media_type)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("表情包归类出错 %s：%s", meme_id[:10], exc)
                continue
            if not result:
                continue
            analysis = result.analysis
            if not result.is_meme:
                # 压根不是表情包（游戏截图/聊天截图/风景照）：直接删掉。
                # 不留在库里占位，也不参与选图。
                try:
                    removed = manager.delete(meme_id)
                    done += 1
                    logger.info(
                        "[表情库] 已剔除非表情包 %s（%s）",
                        meme_id[:10], analysis.core_meaning[:30],
                    )
                except Exception as exc:
                    logger.warning("删除非表情包失败 %s：%s", meme_id[:10], exc)
                continue
            category = result.category
            tags = [
                str(tag)
                for tag in (item.get("tags") or [])
                if str(tag) not in (PENDING_TAG, BLOCKED_TAG, NON_MEME_TAG)
            ]
            tags.append(f"情绪:{analysis.sentiment}")
            if analysis.scene:
                tags.append(f"场景:{analysis.scene[:20]}")
            if analysis.should_send == "否":
                tags.append(BLOCKED_TAG)
            try:
                manager.update(
                    meme_id,
                    category=category,
                    meaning=analysis.core_meaning,
                    tags=tags[:12],
                )
                done += 1
                logger.info(
                    "[表情库] 已归类 %s → %s（%s）",
                    meme_id[:10], category, analysis.core_meaning[:30],
                )
            except Exception as exc:
                logger.warning("写入表情包分类失败 %s：%s", meme_id[:10], exc)
        return done

    async def _categorize_pending_memes(self) -> int:
        """处理「待整理」队列里带「待归类」标记的素材。"""
        manager = getattr(self, "meme_manager", None)
        if not manager:
            return 0
        try:
            items = manager.list_pending_categorization(
                getattr(self, "_meme_categorize_batch", 10)
            )
        except Exception as exc:
            logger.warning("读取待归类素材失败：%s", exc)
            return 0
        if not items:
            return 0
        return await self._categorize_meme_items(items)

    async def _meme_categorize_loop(self) -> None:
        """定时把「待归类」的表情包用大模型分析并归类。

        只处理带「待归类」标记的素材——标记是本功能上线后才加的，
        上线前积压的旧素材不会被翻出来重整。
        """
        if not getattr(self, "_meme_categorize_enabled", True):
            return
        interval = max(300, int(getattr(self, "_meme_categorize_interval", 3600) or 3600))
        logger.info("✓ 表情包自动归类循环已启动（每 %s 秒）", interval)
        while self._running:
            await asyncio.sleep(interval)
            try:
                count = await self._categorize_pending_memes()
                if count:
                    logger.info("[表情库] 自动归类 %s 张", count)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("表情包自动归类出错：%s", exc)

    async def send_meme(
        self,
        session_id: str,
        *,
        meme_id: str = "",
        category: str = "",
        reply_to_id: str = "",
        automatic: bool = False,
    ) -> dict[str, Any]:
        """发送一张表情包；Web 手动发送和 LLM 自动发送共用此链路。"""
        manager = self.meme_manager
        if not manager or not manager.enabled or not self.qq_adapter:
            return {"success": False, "error": "表情包功能未启用"}
        if automatic and not manager.auto_send_enabled:
            return {"success": False, "error": "自动发送未启用"}
        session_id = str(session_id or "").strip()
        if not session_id.startswith(("group_", "private_")):
            return {"success": False, "error": "会话格式不正确"}
        if automatic:
            available, remaining = manager.auto_send_available(session_id)
            if not available:
                if not manager.auto_send_enabled:
                    return {"success": False, "error": "自动发送未启用"}
                return {
                    "success": False,
                    "error": f"自动发图冷却中，还需 {remaining:.0f} 秒",
                }

        # 发送前同步磁盘最新清单：自动收集的新素材可能未进运行内存，
        # 避免「列表能看到、发送却说不存在」。
        await asyncio.to_thread(manager.reload)

        if meme_id:
            item = await asyncio.to_thread(manager.resolve, meme_id)
            if not item:
                return {"success": False, "error": "指定的表情包不存在"}
        else:
            item = await asyncio.to_thread(manager.choose, category, session_id)
        if not item:
            return {"success": False, "error": "没有找到可发送的表情包"}
        payload = await asyncio.to_thread(manager.get_bytes, item.get("id", ""))
        if not payload:
            return {"success": False, "error": "表情文件不存在"}
        _, image_bytes = payload
        try:
            # 历史清单可能还留有 GIF/WebP；发送前统一转成 PNG，避免 NapCat
            # 对动图格式的兼容差异，也保证新旧表情包走同一种发送格式。
            image_bytes = await asyncio.to_thread(manager.to_png_bytes, image_bytes)
        except Exception as exc:
            logger.warning("[表情库] 图片转 PNG 失败：%s", exc)
            return {"success": False, "error": "表情图片无法转换为 PNG", "item": item}
        try:
            send_with_id = getattr(self.qq_adapter, "send_image_with_id", None)
            if callable(send_with_id):
                success, outbound_message_id = await send_with_id(
                    session_id,
                    image_bytes,
                    reply_to_id=(reply_to_id or None),
                )
            else:
                success = await self.qq_adapter.send_image(
                    session_id,
                    image_bytes,
                    reply_to_id=(reply_to_id or None),
                )
                outbound_message_id = str(
                    getattr(self.qq_adapter, "last_sent_message_id", "") or ""
                )
        except Exception as exc:
            logger.warning("[表情库] 发送失败：%s", exc)
            return {"success": False, "error": str(exc)}
        if not success:
            return {"success": False, "error": "QQ 适配器发送失败", "item": item}
        if automatic:
            manager.remember_choice(session_id, item.get("id", ""))
            manager.record_auto_send(session_id)
        await asyncio.to_thread(manager.record_use, item.get("id", ""))
        logger.info("[表情库] 发送成功：分类=%s，会话=%s", item.get("category", ""), session_id)
        return {
            "success": True,
            "item": item,
            "message_id": str(outbound_message_id or ""),
        }

    async def send_images(
        self,
        session_id: str,
        images: list[bytes],
        *,
        text: str = "",
        at_users: list[str] | None = None,
        mode: str = "chunks",
        per_message: int = 9,
    ) -> dict[str, Any]:
        """把多张原图发到指定会话（面板手动发图和脚本共用此链路）。

        mode="chunks"：按 QQ 上限拆成多条消息；mode="forward"：合并成一条。
        图片按原始字节发送，不转码、不压缩。
        """
        if not self.qq_adapter:
            return {"success": False, "error": "QQ 适配器未就绪"}
        session_id = str(session_id or "").strip()
        if not session_id.startswith(("group_", "private_")):
            return {"success": False, "error": "会话格式不正确"}
        payloads = [item for item in (images or []) if item]
        if not payloads:
            return {"success": False, "error": "没有可发送的图片"}
        try:
            result = await self.qq_adapter.send_images(
                session_id,
                payloads,
                text=text,
                at_users=at_users,
                mode=mode,
                per_message=per_message,
            )
        except Exception as exc:
            logger.warning("[发图] 发送失败：%s", exc)
            return {"success": False, "error": str(exc)}
        if result.get("success"):
            logger.info(
                "[发图] 发送成功：会话=%s，模式=%s，共 %s 张，消息数=%s",
                session_id,
                result.get("mode"),
                result.get("sent"),
                result.get("message_count"),
            )
        else:
            logger.warning("[发图] 发送未完全成功：会话=%s，结果=%s", session_id, result)
        return result

    async def _judge_conversation_message(
        self,
        message: Message,
        *,
        continuation_hint: bool = False,
        heuristic_reasons: list[str] | None = None,
        recent_messages: list[Any] | None = None,
    ) -> ConversationJudgeResult:
        """对当前消息做动态目标/接话判断。"""
        if message.message_type == "private":
            return ConversationJudgeResult(
                target="bot",
                intent="answer" if self.trigger_detector else "follow_up",
                should_reply=True,
                confidence=0.99,
                reference_message_id=str(message.message_id or ""),
                target_user_id=str(message.sender_id or ""),
                reason="私聊消息默认进入对话",
                available=True,
                evidence={"source": "private"},
            )

        judge = getattr(self, "conversation_judge", None)
        if not judge:
            return ConversationJudgeResult.unavailable("not_initialized")

        try:
            recent = (
                list(recent_messages)
                if recent_messages is not None
                else self.context_manager.get_window(message.session_id).get_recent(
                    judge.context_messages + 2
                )
            )
            result = await judge.judge(
                message,
                recent,
                heuristic_signals={
                    "mentioned_me": message.mentioned_me,
                    "mentioned_user_ids": message.mentioned_user_ids,
                    "mentioned_others": message.mentioned_others,
                    "reply_to_me": self._is_reply_to_bot(message),
                    "reply_to_qq": message.reply_to_qq or "",
                    "continuation_hint": continuation_hint,
                    "trigger_reasons": heuristic_reasons or [],
                },
            )
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[目标判断] 准备判断失败，回退旧决策：%s", exc)
            return ConversationJudgeResult.unavailable(str(exc))

    def _decide_reply(
        self,
        message: Message,
        is_reply_to_bot: bool,
        continuing: bool = False,
        conversation_judgement: ConversationJudgeResult | None = None,
    ) -> Optional[dict]:
        """发言决策（同步、快速）：返回回复参数，不发言则返回 None"""
        session_id = message.session_id
        group_id = message.group_id or ""
        group_config = self.config.get("groups", {}).get(str(group_id), {})
        is_private = message.message_type == "private"
        self_id = str(self.config.get("qq", {}).get("self_id", ""))
        quoted_bot = bool(message.reply_to_qq) and bool(self_id) and str(message.reply_to_qq) == self_id

        awareness = getattr(self, "session_awareness", None)
        if awareness and message.message_type == "group":
            bot_names = [
                getattr(self.personality, "name", "") or "",
                getattr(self.personality, "nickname", "") or "",
                "小爱",
            ]
            if awareness.is_silence_request(
                message.content or getattr(message, "outer_text", "") or "",
                bot_names=bot_names,
                mentioned_me=bool(message.mentioned_me),
                reply_to_me=is_reply_to_bot,
            ):
                awareness.mute(session_id)
                logger.info("[社交] 被要求闭嘴，本轮不回")
                return None
            if awareness.is_muted(session_id) and not (
                message.mentioned_me or is_reply_to_bot
            ):
                logger.info("[社交] 本群刚被赶，先不插话")
                return None

        judge = (
            conversation_judgement.to_dict()
            if isinstance(conversation_judgement, ConversationJudgeResult)
            else {}
        )
        judge_available = bool(judge.get("available"))
        judge_target = str(judge.get("target") or "")
        judge_should_reply = bool(judge.get("should_reply"))
        judge_intent = str(judge.get("intent") or "")

        # 旧规则只作为模型不可用时的回退线索；不再因为“最近回复过同一人”
        # 自动把任意无标记消息定性成连续对话。
        heuristic_talking_to_others = (
            bool(message.mentioned_others)
            or (bool(message.reply_to_qq) and not quoted_bot)
        )
        if judge_available:
            # 动态判断是「对谁说」的依据，也是最终结论：它点头才回，
            # 判定沉默就不插话。旧概率层只在判定器不可用时兜底接管。
            talking_to_others = judge_target == "other" or heuristic_talking_to_others
            continuing = (
                judge_target == "bot"
                and judge_should_reply
                and judge_intent in {"follow_up", "acknowledge", "answer"}
            )
            allow_probabilistic = ConversationJudge.allows_probabilistic_interjection(judge)
            if not judge_should_reply and not allow_probabilistic:
                logger.info(
                    "[目标判断] 本轮不参与：目标=%s，意图=%s，理由=%s",
                    judge_target,
                    judge_intent,
                    judge.get("reason", ""),
                )
                return None
        else:
            # 判断服务不可用时保守降级：显式信号仍可回复，但不自动续接。
            talking_to_others = heuristic_talking_to_others
            continuing = False

        # 构建社交上下文
        context = SocialContext(
            # 触发检测只能看最外层文字，不能被转发记录/卡片标题中的昵称或问题影响。
            message_content=(message.outer_text if message.segments else message.content),
            sender_id=message.sender_id,
            sender_name=message.sender_name,
            group_id=group_id,
            session_id=session_id,
            mentioned_me=message.mentioned_me,
            reply_to_me=is_reply_to_bot,
        )
        # 群活跃度（近10分钟消息量，真实反映冷热，避免恒为默认值）
        context.group_activity = self.context_manager.get_window(session_id).get_activity_level(
            window_minutes=10
        )

        # 触发检测 + 社交感知分析
        trigger_result = self.trigger_detector.detect(context)
        context.extra["trigger"] = trigger_result
        context.extra["is_private"] = is_private
        context.extra["outer_text"] = (
            message.outer_text if message.segments else message.content
        )
        context.extra["rich_message_only"] = message.rich_only
        context.extra["rich_type"] = message.rich_type
        context.extra["conversation_judgement"] = judge
        context.extra["dynamic_target"] = judge_target if judge_available else ""
        context.extra["mentioned_others"] = bool(message.mentioned_others)
        context.extra["reply_to_other"] = heuristic_talking_to_others
        context.extra["group_base_probability"] = group_config.get(
            "speaking_probability"
        )
        # 回复主模型故障降级时，除明确对 Bot 说的话外一律沉默（见决策器）。
        context.extra["primary_model_down"] = self._reply_model_degraded()
        # 话题兴趣可以参考安全渲染后的富媒体摘要，但强制触发结果已经在上面锁定。
        context.message_content = message.content
        context = self.social_awareness.analyze(context)

        # 话题兴趣不仅影响“想不想插话”，极端厌烦/禁忌话题还应让情绪和
        # 发言权系统看到；明确问到时仍允许生成一条边界回复。
        if context.topic_relevance >= 0.75:
            self.emotional_manager.trigger_event(session_id, "interesting")
        elif context.topic_relevance <= 0.25:
            self.emotional_manager.trigger_event(session_id, "boring")

        # 发言权和行为计划。当前消息已在快速路径进入上下文，因此可直接分析消息拓扑。
        # 解析失败的占位文本（segment 都识别不出）没有可用语义输入，调 LLM
        # 只会产出复读上文 / 输出自己名字这种垃圾回复；按"沉默"对待，直接
        # 跳过整个 bot 决策链，避免触发后续 stale-plan 链路。
        if (message.content or "").strip() == "[无法识别的消息]":
            logger.info(
                f"[静默] 无法识别的消息，跳过机器人决策：{message.content}"
            )
            return

        # 图片/视频没有可用画面摘要时的最终拦截在发送前（媒体复核）完成：
        # 视觉识别是异步的，这里内容可能还是占位符，不能提前判死。

        # 极短消息（≤4 字，如「神了」「666」「乐」）没有足够上下文，生成正文
        # 必然对不上现场；除明确 @ / 引用 Bot 外一律不接。
        short_text = self._plain_short_text(message.content)
        if (
            message.message_type == "group"
            and not message.mentioned_me
            and not is_reply_to_bot
            and not quoted_bot
            and judge_target != "bot"
            and 0 < len(short_text) <= 4
        ):
            logger.info("[静默] 极短消息不接话：%s", short_text)
            return

        window = self.context_manager.get_window(session_id)
        recent_context_messages = window.get_recent(12)
        action_plan = None
        # Bot 自己刚刚发出的回复可能已经追加到窗口末尾，因此不能用
        # `window[-1]` 判断；这里只比较“最新的群友消息”。
        current_is_latest = self._is_latest_user_message(session_id, message)
        current_context_message = self._context_item_for_message(session_id, message)
        if current_is_latest and current_context_message is not None:
            floor_has_name = any(
                reason.startswith("昵称")
                for reason in trigger_result.get("reasons", [])
            )
            if judge_available:
                directed_for_floor = is_private or judge_target == "bot"
            else:
                directed_for_floor = (
                    is_private
                    or message.mentioned_me
                    or quoted_bot
                    or is_reply_to_bot
                    or trigger_result.get("forced_trigger", False)
                    or context.is_emergency
                    or (floor_has_name and context.is_direct_question)
                )
            if directed_for_floor:
                current_context_message.directed_to_bot = True
            if judge_available and judge_intent == "answer":
                context.is_direct_question = True
            floor, action_plan = self.conversation_floor_manager.analyze(
                current_context_message,
                recent_context_messages,
                bot_id=self_id,
                is_private=is_private,
                directed_to_bot=directed_for_floor,
                continuing=continuing,
                mentioned_others=message.mentioned_others,
                ignore_other_target_signal=(
                    judge_available and judge_should_reply
                ),
                allow_dynamic_interjection=(
                    judge_available
                    and judge_should_reply
                    and judge_target != "bot"
                ),
                dynamic_target_user_id=(
                    str(judge.get("target_user_id") or "")
                    if judge_available
                    else ""
                ),
                topic_relevance=context.topic_relevance,
                is_question=context.is_direct_question,
                rich_message_only=message.rich_only,
                rich_type=message.rich_type,
            )
            context.extra["floor"] = floor
            context.extra["action_plan"] = action_plan
            logger.info(
                f"[发言权] 动作={action_plan.action.value}, "
                f"插话成本={floor.interruption_cost:.2f}, 原因={action_plan.reason}"
            )

        # 发言决策
        emotional_state = (
            self.emotional_manager.get_state(session_id)
            if self.emotional_manager.enabled
            else None
        )
        should_speak, reason, probability = self.speaking_decider.should_speak(
            context,
            emotional_bonus=(
                emotional_state.get_speaking_bonus() if emotional_state else 0.0
            )
        )
        logger.info(f"[决策] 发言={should_speak}, 概率={probability:.2f}, 原因={reason}")

        if not should_speak:
            # 被明确点名却保持沉默 → 降低对发话人的关注（真人也会忙/没看见）
            if message.mentioned_me or is_reply_to_bot or (
                judge_available and judge_target == "bot"
            ):
                # 私聊没有群号，用 session_id（private_xxx）作注意力键，避免所有私聊共用一个桶
                self.attention_manager.on_no_reply(
                    message.group_id or session_id, message.sender_id
                )
            return None

        # 判断消息指向：动态判断可用时由模型结果决定；旧触发器仅作回退。
        # - 必须回：@、引用bot、强制触发、紧急
        # - 视为对我说：必须回，或（提到名字/昵称 且 带提问）
        # - 同一人延续对话：bot 刚回复过 TA，TA 没@没引用就接着对 bot 说 → 也算对我说
        # - 其余（纯群聊/自言自语/只是顺口提到名字）→ group，由 LLM 决定插嘴还是潜水
        trigger_reasons = trigger_result.get("reasons", [])
        forced = trigger_result.get("forced_trigger", False)

        has_name = any(r.startswith("昵称") for r in trigger_reasons)
        has_question = any(r == "直接提问" for r in trigger_reasons)
        has_emergency = "紧急" in trigger_reasons

        if judge_available:
            direction = "to_bot" if judge_target == "bot" else "group"
        else:
            must_reply = is_private or message.mentioned_me or quoted_bot or forced or has_emergency
            if must_reply or (has_name and has_question):
                direction = "to_bot"
            else:
                direction = "group"

        # 目标判断排队期间，后面的群友消息可能已经先进入窗口。普通插话
        # 只能针对最新一条群友消息创建候选任务；否则 action_plan 为空时，
        # 收尾/发送复核没有可靠的过期边界，旧消息会在新消息之后抢答。
        # 定向消息（包括模型识别出的隐式续话）仍保留原问题，交给发送前的
        # 定向回复逻辑处理。
        if (
            message.message_type == "group"
            and not current_is_latest
            and direction == "group"
        ):
            logger.info(
                "[发言决策] 消息已过期，跳过普通插话：%s",
                message.message_id or message.sender_id,
            )
            return None
        logger.debug(
            f"[指向] {direction}（触发：{trigger_reasons}，延续对话={continuing}）"
        )

        if (
            awareness
            and message.message_type == "group"
            and not (message.mentioned_me or is_reply_to_bot)
            and not awareness.claim_utterance(
                session_id, message.sender_id, message.content
            )
        ):
            logger.info("[社交] 同一句话已在其他群处理，本群跳过")
            return None

        return {
            "direction": direction,
            "probability": probability,
            "emotional_state": emotional_state,
            "context": context,
            "action_plan": action_plan,
            "conversation_judgement": judge,
        }

    def _refresh_action_plan_after_wait(
        self,
        message: Message,
        direction: str,
        action_plan,
        conversation_judgement: dict | None = None,
    ) -> tuple[object, bool]:
        """思考延迟后用最新群聊重新校验非定向行为计划。

        定向回复由新消息到达时的任务替换机制负责；普通插话则可能在等待期间
        迎来新群消息。此时沿用旧的 REACT/REPLY 计划容易出现"按旧消息组织，
        却对新上下文作答"，所以在未过期时将计划切换到最新群友消息。
        """
        if not action_plan or action_plan.directed or direction != "group":
            return action_plan, False

        recent = self.context_manager.get_window(message.session_id).get_recent(30)
        newer = [
            item for item in recent
            if not item.is_bot and item.timestamp > action_plan.target_timestamp
        ]
        if not newer:
            return action_plan, False

        judgement = conversation_judgement or {}
        judgement_available = bool(judgement.get("available"))
        dynamic_should_reply = bool(judgement.get("should_reply"))
        dynamic_target = str(judgement.get("target") or "")

        # 如果最新消息已经经过动态判断并明确允许参与，不能再用旧 plan
        # 的机械“有人先回答/话题已变”信号把它取消；否则模型判断只在前一
        # 步骤生效，到了发送复核又被旧规则覆盖。
        if not (judgement_available and dynamic_should_reply):
            cancel, cancel_reason = self.conversation_floor_manager.should_cancel(
                action_plan,
                recent,
                bot_id=str(self.config.get("qq", {}).get("self_id", "")),
            )
            if cancel:
                logger.info(f"[发送复核] 放弃回复：{cancel_reason}")
                return None, True

        latest = newer[-1]
        self_id = str(self.config.get("qq", {}).get("self_id", ""))
        if (
            not judgement_available
            and (
                latest.directed_to_bot
                or (
                    latest.reply_to_qq and self_id
                    and str(latest.reply_to_qq) == self_id
                )
            )
        ):
            # 新的定向消息应该由 _handle_message 创建的新任务负责，旧插话不抢答。
            logger.info("[发送复核] 新消息已明确对机器人说，放弃旧插话")
            return None, True

        # 内容无法渲染（segment 都解析不出来）→ 没有可用语义输入，硬插话
        # 只会让 LLM 复读上文或输出自己名字这种垃圾。直接放弃旧插话。
        if latest.content.strip() == "[无法识别的消息]":
            logger.info(
                "[发送复核] 最新消息无法识别（%s），放弃旧插话", latest.content
            )
            return None, True

        try:
            topic_relevance = self.social_awareness.topic_analyzer.analyze_relevance(
                latest.content
            )
        except Exception:
            topic_relevance = 0.5

        latest_probe = SocialContext(message_content=latest.content)
        try:
            self.trigger_detector.detect(latest_probe)
        except Exception:
            pass
        rich_markers = (
            "[链接", "[卡片", "[小程序", "[图片", "[表情包", "[动画表情",
            "[视频", "[合并转发",
        )
        # 渲染失败（无法识别的消息段）的占位文本也算"无可用文字"，与
        # 纯富媒体等同——LLM 没有可用的语义输入，硬调只会产出"复读上
        # 一句"或"输出自己名字"这类垃圾回复。
        unparseable_placeholder = latest.content.strip() == "[无法识别的消息]"
        rich_message_only = latest.content.lstrip().startswith(rich_markers) or unparseable_placeholder
        rich_type = ""
        if latest.content.lstrip().startswith("[图片"):
            rich_type = "image"
        elif latest.content.lstrip().startswith(("[表情包", "[动画表情")):
            rich_type = "mface"
        elif latest.content.lstrip().startswith("[视频"):
            rich_type = "video"
        elif unparseable_placeholder:
            # 没有可用文字、也没有明确富类型，至少别让 plan 当成普通文本。
            rich_type = "unknown"

        # 最新消息本身已经由快速路径写入上下文；这里仅重新计算发言权计划，
        # 不重新抽一次随机概率，避免同一条候选回复被随机数重复改变。
        dynamic_is_directed = judgement_available and dynamic_target == "bot"
        dynamic_continuing = dynamic_is_directed and str(
            judgement.get("intent") or ""
        ) in {"follow_up", "acknowledge", "answer"}
        # 动态判断已经确认要参与时，不能再让旧的 @/回复机械信号或“纯链接
        # 不点评”规则把 action plan 改回 silent；对话模型才是当前消息的
        # 目标裁判，floor 只负责决定以多短的方式接话。
        allow_dynamic_interjection = judgement_available and dynamic_should_reply
        plan_rich_only = rich_message_only
        if allow_dynamic_interjection and rich_type not in (
            "image", "mface", "face", "video"
        ):
            plan_rich_only = False
        _, refreshed = self.conversation_floor_manager.analyze(
            latest,
            recent,
            bot_id=self_id,
            is_private=False,
            directed_to_bot=dynamic_is_directed,
            continuing=dynamic_continuing,
            mentioned_others=[
                str(user_id)
                for user_id in getattr(latest, "mentioned_user_ids", ())
                if str(user_id) != self_id
            ],
            ignore_other_target_signal=allow_dynamic_interjection,
            dynamic_target_user_id=str(judgement.get("target_user_id") or ""),
            allow_dynamic_interjection=allow_dynamic_interjection,
            topic_relevance=topic_relevance,
            is_question=latest_probe.is_direct_question,
            rich_message_only=plan_rich_only,
            rich_type=rich_type,
        )
        if allow_dynamic_interjection and refreshed.action == ActionType.SILENT:
            # 仍保留“短接话”边界，不把动态判断升级成长篇回答；这里只是
            # 将没有机械 floor 分支的消息转成可执行的最小回复计划。
            refreshed = replace(
                refreshed,
                action=ActionType.REACT,
                tone="自然接一句，不复述前文",
                max_chars=14,
                wait_multiplier=1.0,
                directed=False,
                reason="动态判断允许参与，采用短接话",
            )
        if refreshed.action.value == "silent":
            logger.info("[发送复核] 最新上下文不适合插话，放弃旧回复")
            return None, True

        logger.info(
            "[发送复核] 插话计划更新：%s → %s，目标=%s",
            action_plan.action.value,
            refreshed.action.value,
            latest.message_id or latest.sender_id,
        )
        return refreshed, False

    def _latest_user_context_message(self, session_id: str):
        """返回会话中最新的群友消息对象。"""
        recent = self.context_manager.get_window(session_id).get_recent(50)
        for item in reversed(recent):
            if not item.is_bot:
                return item
        return None

    def _context_message_as_platform_message(
        self,
        session_id: str,
        item,
    ) -> Message:
        """把窗口消息转换成动态判断器/生成器可复用的统一消息对象。"""
        self_id = str(self.config.get("qq", {}).get("self_id", "") or "")
        mentioned_ids = [
            str(value) for value in getattr(item, "mentioned_user_ids", ()) if str(value)
        ]
        mentioned_others = [
            value for value in mentioned_ids if value not in {self_id, "all"}
        ]
        content = str(getattr(item, "content", "") or "")
        rich_type = ""
        if content.startswith("[图片"):
            rich_type = "image"
        elif content.startswith(("[表情包", "[动画表情")):
            rich_type = "mface"
        elif content.startswith("[视频"):
            rich_type = "video"
        elif content.startswith("[链接"):
            rich_type = "link"
        return Message(
            message_id=str(getattr(item, "message_id", "") or ""),
            message_type="group",
            sender_id=str(getattr(item, "sender_id", "") or ""),
            sender_name=str(getattr(item, "sender_name", "") or "历史用户"),
            group_id=str(session_id).removeprefix("group_"),
            content=content,
            raw_content=content,
            mentioned_me=self_id in mentioned_ids if self_id else False,
            mentioned_user_ids=mentioned_ids,
            mentioned_others=mentioned_others,
            reply_to_id=getattr(item, "reply_to_id", None),
            reply_to_qq=getattr(item, "reply_to_qq", None),
            quoted_content=str(getattr(item, "quoted_content", "") or ""),
            outer_text=content,
            rich_only=content.startswith((
                "[链接", "[卡片", "[小程序", "[图片", "[表情包", "[动画表情",
                "[视频", "[合并转发",
            )),
            rich_type=rich_type,
        )

    async def _judge_context_message(
        self,
        session_id: str,
        item,
        *,
        continuation_hint: bool = False,
    ) -> ConversationJudgeResult:
        """等待期间有新消息时，对最新消息再次做目标判断。"""
        judge = getattr(self, "conversation_judge", None)
        if not judge or not item:
            return ConversationJudgeResult.unavailable("not_initialized")
        platform_message = self._context_message_as_platform_message(session_id, item)
        recent = self.context_manager.get_window(session_id).get_recent(
            judge.context_messages + 2
        )
        return await judge.judge(
            platform_message,
            recent,
            heuristic_signals={
                "mentioned_me": platform_message.mentioned_me,
                "mentioned_user_ids": platform_message.mentioned_user_ids,
                "mentioned_others": platform_message.mentioned_others,
                "reply_to_me": self._is_reply_to_bot(platform_message),
                "reply_to_qq": platform_message.reply_to_qq or "",
                "continuation_hint": continuation_hint,
            },
        )

    async def _prepare_automatic_meme(
        self,
        session_id: str,
        current_message: Message,
        reply: str,
        direction: str,
        *,
        category: str | None = None,
        meme_id: str = "",
    ) -> tuple[dict[str, Any] | None, str]:
        """为自动发图挑选候选素材，并做发送前语义复核。"""
        manager = self.meme_manager
        if not manager:
            return None, "表情库未初始化"
        if not manager.auto_send_enabled:
            return None, "自动发送未启用"

        available, remaining = manager.auto_send_available(session_id)
        if not available:
            return None, f"自动发图冷却中，还需 {remaining:.0f} 秒"

        await asyncio.to_thread(manager.reload)
        if meme_id:
            candidate = await asyncio.to_thread(manager.resolve, meme_id)
        else:
            candidate = await asyncio.to_thread(
                manager.choose,
                category or "",
                session_id,
                remember=False,
            )
        if not candidate:
            return None, "没有找到匹配的表情素材"

        judge = getattr(self, "conversation_judge", None)
        if not judge:
            return None, "语义复核器不可用"
        recent = self.context_manager.get_window(session_id).get_recent(16)
        try:
            review = await judge.review_meme_send(
                current_message,
                recent,
                candidate,
                reply=reply,
                direction=direction,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return None, f"表情语义复核失败：{exc}"
        if (
            not review.available
            or not review.should_reply
            or not (review.evidence or {}).get("should_send_meme")
        ):
            return None, review.reason or "当前语境不适合发图"
        return candidate, review.reason or "语境匹配"

    @staticmethod
    def _plain_short_text(content: str) -> str:
        """去掉表情码、富媒体标记后的纯文本，用于判断消息是否只有几个字。"""
        text = str(content or "")
        text = re.sub(r"<faceType=[^>]*>", "", text)
        text = re.sub(r"\[[^\]]{0,20}\]", " ", text)
        return text.strip()

    @staticmethod
    def _has_objective_media_evidence(message: Message) -> bool:
        """判断纯图片消息是否已有可供生成使用的客观画面摘要。"""
        content = str(getattr(message, "content", "") or "").strip()
        if not content:
            return False
        if any(
            marker in content
            for marker in (
                "看不清画面",
                "[图片]",
                "[表情包]",
                "[QQ表情]",
                "[动画表情]",
                "视觉识别不确定",
            )
        ):
            return False
        return bool(re.search(r"画面是", content))

    @staticmethod
    def _context_marker(item):
        """返回窗口消息的稳定标记；同时兼容平台 Message 和 ContextMessage。"""
        message_id = str(getattr(item, "message_id", "") or "")
        if message_id:
            # 富媒体增强会异步改写 content；有平台消息 id 时只比较身份，
            # 避免“识图完成”被误当成新群消息，触发旧任务反复切换。
            return (
                message_id,
                str(getattr(item, "sender_id", "") or ""),
            )
        timestamp = getattr(item, "timestamp", None)
        if hasattr(timestamp, "isoformat"):
            timestamp = timestamp.isoformat()
        return (
            str(timestamp or ""),
            str(getattr(item, "sender_id", "") or ""),
            str(getattr(item, "content", "") or ""),
        )

    @staticmethod
    def _context_item_matches_message(item, message: Message) -> bool:
        """判断窗口中的消息是否对应一条刚收到的平台消息。"""
        item_id = str(getattr(item, "message_id", "") or "")
        message_id = str(getattr(message, "message_id", "") or "")
        if item_id and message_id:
            return item_id == message_id
        return (
            str(getattr(item, "sender_id", "") or "")
            == str(getattr(message, "sender_id", "") or "")
            and str(getattr(item, "content", "") or "")
            == str(getattr(message, "content", "") or "")
        )

    def _later_messages_from_same_sender(self, session_id: str, message: Message):
        """思考等待期间，同一发送者在当前消息之后补的话。"""
        current_id = str(message.message_id or "")
        sender_id = str(message.sender_id or "")
        later = []
        passed = not current_id
        for item in self.context_manager.get_window(session_id).get_recent(40):
            if getattr(item, "is_bot", False):
                continue
            item_id = str(getattr(item, "message_id", "") or "")
            if current_id and item_id == current_id:
                passed = True
                continue
            if not passed:
                continue
            if str(getattr(item, "sender_id", "") or "") == sender_id:
                later.append(item)
        return later

    def _latest_user_context_marker(self, session_id: str):
        """返回会话里最新群友消息的稳定标记，用于检测收尾窗口是否被打断。"""
        recent = self.context_manager.get_window(session_id).get_recent(30)
        for item in reversed(recent):
            if not item.is_bot:
                return self._context_marker(item)
        return None

    def _cancel_pending_group_interjection(self, message: Message) -> bool:
        """新群消息到达时取消尚未发送的普通插话，避免旧候选接错新话题。"""
        if message.message_type != "group":
            return False
        session_id = message.session_id
        task = self._reply_tasks.get(session_id)
        if task is None or task.done():
            return False
        decision = self._reply_task_decisions.get(session_id) or {}
        if decision.get("explicit_directed") or decision.get("sending_started"):
            return False
        # 普通插话只对触发它的那一轮有效，但"有效"的判据是**对话对象没变**：
        # 群里有人接着闲聊，不该让一条已经判定该说、正在生成的草稿作废
        # （实测约 45% 的插话死在这条机械信号上）。只有新消息明确叫 Bot、
        # 或明确指向别人（@/引用）时，才把这一轮让出去。
        if not self._interjection_target_shifted(message):
            return False

        task.cancel()
        logger.info(
            "[发送复核] 新消息换了对话对象，取消未完成的普通插话：%s",
            message.message_id or message.sender_id or session_id,
        )
        return True

    def _interjection_target_shifted(self, item) -> bool:
        """这条群消息是否把对话对象换走了。

        只有「有人在叫 Bot」或「这条消息明确指向别人（@ / 引用）」才算换
        对象；群友之间单纯接着闲聊不改变对象，旧插话不必因此作废。
        """
        self_id = str((self.config.get("qq") or {}).get("self_id", "") or "")
        if getattr(item, "directed_to_bot", False):
            return True
        if getattr(item, "mentioned_me", False):
            return True
        mentioned = [
            str(user_id)
            for user_id in (getattr(item, "mentioned_user_ids", None) or [])
            if str(user_id)
        ]
        if any(user_id != self_id for user_id in mentioned):
            return True
        reply_to_qq = str(getattr(item, "reply_to_qq", "") or "")
        if reply_to_qq:
            return bool(self_id) and reply_to_qq != self_id
        if str(getattr(item, "reply_to_id", "") or ""):
            # 平台没给出被引用者 qq：无法确认是在跟 Bot 说话，宁可让位。
            return True
        return False

    def _interjection_max_new_messages(self) -> int:
        """生成期间最多容忍多少条新消息；超过就当话题已经跑掉了。"""
        try:
            value = int(
                (self.config.get("reply") or {}).get(
                    "interjection_max_new_messages", 3
                )
            )
        except (TypeError, ValueError):
            value = 3
        return max(1, value)

    def _interjection_draft_stale(self, session_id: str, decision: dict | None) -> bool:
        """生成期间的草稿是否已经过时：只有换对象或话题跑远才算。

        旧逻辑是"窗口里出现任何新群消息即作废"，实测把大量已经判定该说、
        也已经生成完的插话丢掉了。现在改成看内容：新消息里有指向别人的
        信号，或纯粹的新消息堆到阈值条数，才判过期。
        """
        marker = (decision or {}).get("context_marker")
        if not marker:
            return False
        try:
            recent = self.context_manager.get_window(session_id).get_recent(40)
        except Exception:
            return False
        newer = []
        passed = False
        for item in recent:
            if not passed:
                if (
                    not getattr(item, "is_bot", False)
                    and self._context_marker(item) == marker
                ):
                    passed = True
                continue
            if not getattr(item, "is_bot", False):
                newer.append(item)
        if not newer:
            return False
        if any(self._interjection_target_shifted(item) for item in newer):
            return True
        return len(newer) >= self._interjection_max_new_messages()

    def _context_marker_for_message(self, session_id: str, message: Message):
        """返回某条入站消息在窗口中的标记，而不是调用时刻的 latest 标记。"""
        item = self._context_item_for_message(session_id, message)
        if item is not None:
            return self._context_marker(item)
        # 快速路径异常时仍给出可比较的退化标记；后续会被最新消息检测挡住。
        return self._context_marker(message)

    def _context_item_for_message(self, session_id: str, message: Message):
        """找出窗口中对应的入站消息，忽略之后追加的 Bot 回复。"""
        recent = self.context_manager.get_window(session_id).get_recent(50)
        for item in reversed(recent):
            if not item.is_bot and self._context_item_matches_message(item, message):
                return item
        return None

    def _is_latest_user_message(self, session_id: str, message: Message) -> bool:
        """判断入站消息是否仍是窗口里最新的群友消息。"""
        latest = self._latest_user_context_message(session_id)
        return bool(latest and self._context_item_matches_message(latest, message))

    async def _wait_for_group_settle(
        self,
        session_id: str,
        action_plan,
        *,
        explicit_directed: bool | None = None,
    ) -> None:
        """等待普通群聊短暂安静，再把最新上下文交给 LLM。

        这是插话和定向回复的边界：明确 @/引用 bot 的消息不走这里；普通群聊
        只等待一个很短的 idle 窗口。新消息会重置 idle 计时，但总等待有上限，
        所以热闹群聊最终仍会进入一次最新上下文的判断。
        """
        directed_without_settle = (
            action_plan
            and action_plan.directed
            and (explicit_directed is None or explicit_directed)
        )
        if (
            not action_plan
            or directed_without_settle
            or not self.conversation_floor_manager
        ):
            return

        floor = self.conversation_floor_manager
        idle_seconds = max(0.2, float(getattr(floor, "settle_window_seconds", 0.7)))
        max_seconds = max(
            idle_seconds,
            float(getattr(floor, "settle_max_seconds", 2.4)),
        )
        marker = self._latest_user_context_marker(session_id)
        if marker is None:
            return

        started = time.monotonic()
        while True:
            remaining = max_seconds - (time.monotonic() - started)
            if remaining <= 0:
                logger.debug("[发言收尾] 达到 %.1fs 上限，使用当前群聊上下文", max_seconds)
                return

            await asyncio.sleep(min(idle_seconds, remaining))
            latest = self._latest_user_context_marker(session_id)
            if latest == marker:
                logger.debug("[发言收尾] 群聊已安静 %.1fs，开始分析", idle_seconds)
                return

            marker = latest
            logger.debug("[发言收尾] 检测到新群消息，继续等待 %.1fs", idle_seconds)

    @staticmethod
    async def _validate_retried_reply(
        judge,
        message: Message,
        recent_messages: list,
        reply: str,
        direction: str,
        conversation_judgement: dict | None = None,
    ) -> tuple[bool, str]:
        """重生成稿必须再通过一次质量复核；复核不可用时按未通过处理。"""
        review_kwargs = {"direction": direction}
        # 兼容仍使用旧签名的测试替身/外部 Judge；正式实现会复用同一份语用判断。
        if conversation_judgement:
            review_kwargs["conversation_judgement"] = conversation_judgement
        try:
            review = await judge.review_reply(
                message,
                recent_messages,
                reply,
                **review_kwargs,
            )
        except TypeError as exc:
            if not conversation_judgement or "conversation_judgement" not in str(exc):
                raise
            # 旧版外部 Judge 仍可完成基础复核，只是没有语用契约。
            review = await judge.review_reply(
                message,
                recent_messages,
                reply,
                direction=direction,
            )
        if not review.available:
            return False, "重答复核不可用"
        if review.should_reply:
            return True, ""
        return False, str(review.reason or "重答仍未通过语义复核")

    async def _compose_and_send(self, message: Message, decision: dict) -> None:
        """慢路径：思考延迟 → 用最新上下文生成回复 → 发送"""
        session_id = message.session_id
        # 私聊没有群号，用 session_id（private_xxx）作注意力键，与 _handle_message 一致。
        group_id = message.group_id or session_id
        direction = decision["direction"]
        probability = decision["probability"]
        emotional_state = decision["emotional_state"]
        context = decision["context"]
        action_plan = decision.get("action_plan")
        conversation_judgement = decision.get("conversation_judgement") or {}
        # 只有真实 @/引用/私聊才拥有定向回复的过期保护；模型判断出的隐式
        # 续话仍要服从后续群消息，避免把猜测当成硬指向。
        explicit_directed = bool(decision.get("explicit_directed"))
        effective_context_item = None
        effective_message_id = str(message.message_id or "")


        try:
            enrichment_task = decision.get("enrichment_task")
            if enrichment_task:
                try:
                    # 识别任务是共享的（后续消息可能还在等它），回复被取消时
                    # 不能把它一起取消掉，所以用 shield 包一层。
                    await asyncio.shield(enrichment_task)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("富媒体增强失败，使用占位符继续：%s", exc)

            # 等富媒体增强完成后再检查，避免把本来可以识别的图片在决策
            # 阶段提前当成“看不清”。普通群聊无客观摘要时不制造无依据回应；
            # 明确 @/引用 Bot 仍允许生成诚实的澄清回复。
            if (
                message.message_type == "group"
                and direction == "group"
                and not explicit_directed
                and message.rich_only
                and message.rich_type in {"image", "mface", "face", "video"}
                and not self._has_objective_media_evidence(message)
            ):
                logger.info(
                    "[媒体复核] 图片没有客观识别摘要，普通群聊本轮不插话：%s",
                    message.message_id or message.sender_id,
                )
                return

            # === 思考延迟（期间新消息会进入上下文，等对方把话说完） ===
            await self.thinking_delay.wait(
                message_length=len(message.content),
                topic_familiarity=context.topic_familiarity,
                emotional_modifier=(
                    (emotional_state.get_thinking_delay_multiplier() if emotional_state else 1.0)
                    * (action_plan.wait_multiplier if action_plan else 1.0)
                )
            )

            # 定向回复按原有节奏及时处理；普通插话再补一个很短的 debounce，
            # 避免 LLM 只看到“享年4级”就抢先点评，错过后面紧接着的“猝/翻车”语境。
            await self._wait_for_group_settle(
                session_id,
                action_plan,
                explicit_directed=explicit_directed,
            )

            # 定向回复默认保留原问题，但同一人在思考期间改口对别人说时必须撤稿，
            # 否则会把「你都认识？」这类群友互问误答成对 Bot 说。
            if message.message_type == "group":
                later_from_sender = self._later_messages_from_same_sender(
                    session_id, message
                )
                if later_from_sender:
                    known_users = {
                        str(item.sender_id): str(item.sender_name or "")
                        for item in self.context_manager.get_window(
                            session_id
                        ).get_recent(40)
                        if item.sender_id
                    }
                    divert_reason = ConversationJudge.followup_diverts_directed_reply(
                        message,
                        later_from_sender,
                        bot_id=str(self.config.get("qq", {}).get("self_id", "") or ""),
                        bot_names=[
                            getattr(self.personality, "name", "") or "",
                            getattr(self.personality, "nickname", "") or "",
                            "爱丽丝",
                            "小艾",
                        ],
                        known_users=known_users,
                    )
                    if divert_reason:
                        logger.info("[发送复核] %s，放弃草稿", divert_reason)
                        return

            # 普通插话等待期间如果局势真的变了（换了对话对象，或新消息堆到
            # 阈值），先对最新消息重新做动态目标判断；单纯有人接着闲聊不算，
            # 否则草稿会被一条无关消息带偏去答新话题。定向回复仍保留原问题。
            if (
                message.message_type == "group"
                and not explicit_directed
                and self._interjection_draft_stale(session_id, decision)
            ):
                latest_item = self._latest_user_context_message(session_id)
                latest_judgement = await self._judge_context_message(
                    session_id,
                    latest_item,
                    continuation_hint=False,
                )
                if latest_judgement.available:
                    latest_id = str(getattr(latest_item, "message_id", "") or "")
                    self.context_manager.update_message_analysis(
                        session_id,
                        latest_id,
                        directed_to_bot=(latest_judgement.target == "bot"),
                        target=latest_judgement.target,
                        intent=latest_judgement.intent,
                        confidence=latest_judgement.confidence,
                        reason=latest_judgement.reason,
                    )
                    if not latest_judgement.should_reply:
                        logger.info("[发送复核] 最新消息经动态判断不应参与")
                        return
                    if latest_judgement.target == "bot":
                        # 新定向消息会由 _handle_message 的任务替换机制负责。
                        logger.info("[发送复核] 最新消息已动态判断为对机器人说，放弃旧插话")
                        return
                    conversation_judgement = latest_judgement.to_dict()
                    effective_context_item = latest_item
                    effective_message_id = str(latest_id or "")
                    decision["context_marker"] = self._latest_user_context_marker(
                        session_id
                    )
                else:
                    # 旧判断只属于原始触发消息，不能在目标已经切换后继续
                    # 作为新消息的生成约束；本轮改用本地 floor 的保守回退。
                    conversation_judgement = {}

            # 思考期间群聊可能已经向前发展；普通插话过期时放弃，仍适合时
            # 把行为计划切换到最新群友消息，避免旧计划套新上下文。
            action_plan, plan_cancelled = self._refresh_action_plan_after_wait(
                message,
                direction,
                action_plan,
                conversation_judgement=conversation_judgement,
            )
            if plan_cancelled:
                return

            # 如果插话计划已经切到等待期间的新消息，搜索判断、挫败检测等仍使用
            # 旧触发消息会造成“计划回 m2、搜索却搜 m1”的错位。保持定向回复的
            # 原始消息语义不变，只对非定向插话同步当前目标内容。
            generation_message = message.content
            if action_plan and not action_plan.directed and action_plan.target_message_id:
                for candidate in reversed(
                    self.context_manager.get_window(session_id).get_recent(30)
                ):
                    if str(candidate.message_id or "") == str(action_plan.target_message_id):
                        generation_message = candidate.content
                        effective_context_item = candidate
                        effective_message_id = str(candidate.message_id or "")
                        break

            if effective_context_item is None and effective_message_id:
                for candidate in reversed(
                    self.context_manager.get_window(session_id).get_recent(50)
                ):
                    if str(candidate.message_id or "") == effective_message_id:
                        effective_context_item = candidate
                        break

            effective_message = message
            if effective_context_item is not None and (
                str(getattr(effective_context_item, "message_id", "") or "")
                != str(message.message_id or "")
            ):
                effective_message = self._context_message_as_platform_message(
                    session_id, effective_context_item
                )

            # 普通插话的目标如果在动态判断后又变了，新的消息处理任务会重新
            # 决定是否发言；旧任务不得把过期草稿发进群。
            if (
                message.message_type == "group"
                and not explicit_directed
                and decision.get("context_marker")
                != self._latest_user_context_marker(session_id)
                and effective_message_id == str(message.message_id or "")
            ):
                logger.info("[发送复核] 普通插话目标已过期，放弃旧草稿")
                return

            # 记忆查询按最终候选消息执行，避免等待后换了目标但仍召回旧问题。
            target_user_ids = self._profile_target_ids(effective_message)
            memories = await self._retrieve_memories(
                generation_message,
                session_id,
                exclude_id=effective_message_id or message.message_id,
                target_user_ids=target_user_ids,
            )

            # === 构建提示词（此刻的上下文 = 思考期间的最新消息，不会回旧话题） ===
            context_prompt = self.context_manager.build_context_prompt(
                session_id=session_id,
                bot_name=self.personality.name,
                # 人格已经作为 system message 注入 ReplyGenerator，避免重复两遍。
                persona_prompt="",
                memories=memories,
                bot_id=str(self.config.get("qq", {}).get("self_id", "") or ""),
                focus_message_id=effective_message_id,
                max_messages=self.context_manager.max_messages,
            )

            # 群日报只补充当前发言者/@对象/被回复对象的标签，不把整份名单塞进来。
            target_names = set()
            target_set = set(target_user_ids)
            for item in self.context_manager.get_window(session_id).get_recent(40):
                if str(getattr(item, "sender_id", "") or "") in target_set:
                    name = str(getattr(item, "sender_name", "") or "").strip()
                    if name:
                        target_names.add(name)
            for memory in memories:
                meta = memory.metadata or {}
                if str(meta.get("sender_id") or "") in target_set:
                    name = str(meta.get("sender_name") or "").strip()
                    if name:
                        target_names.add(name)
            context_prompt = await self._augment_context_with_group_reports(
                session_id,
                context_prompt,
                target_user_ids=target_user_ids,
                target_names=sorted(target_names),
            )

            # === 命中的群黑话：只注入本轮对话里真正出现的词条 ===
            glossary = []
            person_aliases = []
            try:
                if (
                    getattr(self, "long_term_memory_enabled", True)
                    and self._slang_config.get("enabled", True)
                ):
                    target_ids = self._profile_target_ids(effective_message)
                    matched_aliases = (
                        await self.memory_storage.match_person_aliases(target_ids)
                        if target_ids else []
                    )
                    glossary = await self.memory_storage.match_slang(
                        generation_message,
                        session=session_id,
                        limit=self._slang_config.get("max_inject", 8),
                        exclude_terms=[
                            alias.get("alias", "") for alias in matched_aliases
                        ],
                    )
                    if glossary:
                        await self.memory_storage.bump_slang_hits(
                            [g["id"] for g in glossary]
                        )
                        logger.info(
                            "[黑话] 本轮注入 %d 条：%s",
                            len(glossary), "、".join(g["term"] for g in glossary),
                        )
                    if matched_aliases:
                        sender_id = str(effective_message.sender_id or "")
                        reply_to_qq = str(effective_message.reply_to_qq or "")
                        mentioned_ids = {
                            str(value) for value in (effective_message.mentioned_user_ids or [])
                        }
                        for alias in matched_aliases:
                            qq_id = str(alias.get("qq_id") or "")
                            roles = []
                            if qq_id == sender_id:
                                roles.append("当前发言者")
                            if qq_id == reply_to_qq:
                                roles.append("引用对象")
                            if qq_id in mentioned_ids:
                                roles.append("@对象")
                            alias["roles"] = roles or ["相关成员"]
                        person_aliases = matched_aliases[:8]
            except Exception as exc:
                logger.debug("黑话匹配失败：%s", exc)

            # 表达模式按当前群和附近消息的语境召回；它们是可忽略的风格参考，
            # 不进入事实记忆，也不会从其他群带入。
            expression_patterns = []
            try:
                expression_cfg = getattr(
                    self, "_expression_learning_config", {}
                ) or {}
                if (
                    getattr(self, "long_term_memory_enabled", True)
                    and expression_cfg.get("enabled", True)
                    and session_id.startswith("group_")
                ):
                    recent_expression_context = self.context_manager.get_window(
                        session_id
                    ).get_recent(4)
                    expression_query = "\n".join(
                        [f"当前消息（优先）：{generation_message}"]
                        + [item.content for item in recent_expression_context[-3:]]
                    )[:1000]
                    matched_patterns = await self.memory_storage.semantic_search(
                        query=expression_query,
                        session=session_id,
                        limit=max(1, min(3, int(expression_cfg.get("max_inject", 3)))),
                        half_life_days=90,
                        similarity_weight=self.memory_similarity_weight,
                        decay_presets=self.memory_decay_presets,
                        memory_types=["expression_pattern"],
                        strict_session=True,
                    )
                    expression_patterns = [
                        {
                            "situation": str((memory.metadata or {}).get("situation") or ""),
                            "style": str((memory.metadata or {}).get("style") or ""),
                        }
                        for memory in matched_patterns
                        if (memory.metadata or {}).get("situation")
                        and (memory.metadata or {}).get("style")
                    ][:3]
                    if expression_patterns:
                        await self.memory_storage.update_access_many(
                            [memory.id for memory in matched_patterns if memory.id]
                        )
            except Exception as exc:
                logger.debug("表达习惯召回失败：%s", exc)

            # === 生成回复（direction 控制是否可沉默） ===
            try:
                gen_result = await self.reply_generator.generate(
                    context_prompt=context_prompt,
                    current_message=generation_message,
                    emotional_state=emotional_state,
                    direction=direction,
                    action_plan=action_plan.to_dict() if action_plan else None,
                    session_id=session_id,
                    glossary=glossary,
                    person_aliases=person_aliases,
                    expression_patterns=expression_patterns,
                    conversation_judgement=conversation_judgement,
                    current_message_context=self._reply_situation_fields(
                        session_id,
                        effective_message,
                        conversation_judgement,
                    ),
                    persona_prompt=self._persona_prompt_for(group_id),
                    speaking_style=self._speaking_style_for(group_id),
                    group_flavor=self._group_flavor_for(group_id),
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"生成回复时出错：{e}", exc_info=True)
                if direction == "to_bot":
                    self.attention_manager.on_no_reply(group_id, message.sender_id)
                return

            # generator 返回 dict / None；老调用兜底仍兼容字符串返回。
            if gen_result is None:
                reply = None
                tool_meme_category = None
                tool_meme_id = ""
                tool_meme_called = False
            elif isinstance(gen_result, dict):
                reply = gen_result.get("reply")
                tool_meme_category = gen_result.get("meme_category")
                tool_meme_id = (gen_result.get("meme_id") or "").strip()
                tool_meme_called = bool(gen_result.get("meme_called"))
            else:
                # 兼容：旧版本直接返回 str
                reply = gen_result
                tool_meme_category = None
                tool_meme_id = ""
                tool_meme_called = False

            # LLM 选择沉默（群友互聊/自言自语时的正常行为）。
            # 但 generator 可能用 send_meme 工具调用单独发图、文本为空——这是合法
            # 的「只发表情包」路径，让它继续走到 send_meme 通道，不要被吞掉。
            # tool_meme_called 是 LLM 显式调工具的事实旗标（独立于 args 是否为空），
            # 用它做兜底，避免空 category/空 id 的随机抽图路径被这里误判为沉默。
            has_meme_intent = bool(tool_meme_called or tool_meme_category or tool_meme_id)
            if reply is None and not has_meme_intent:
                logger.info(f"[沉默] 回复方向={direction}，不参与该条消息")
                if direction == "to_bot":
                    self.attention_manager.on_no_reply(group_id, message.sender_id)
                return
            # reply 为 None 但有表情包要发 → 当成空字符串处理，下游分支会跳过
            # 文字发送直接走 send_meme 通道。
            if reply is None:
                reply = ""

            # 语义复读复核：先用低成本词面重叠筛出可疑草稿，再让动态判断器
            # 区分“正常沿用关键词回答”和“只是把用户的话换个说法重述”。
            judge = getattr(self, "conversation_judge", None)
            review_text = reply
            if self.meme_manager:
                review_text, _ = self.meme_manager.strip_directives(review_text)
            recent_context_for_review = self.context_manager.get_window(
                session_id
            ).get_recent(16)
            recent_texts = [
                m.content for m in recent_context_for_review if not m.is_bot
            ]
            if judge and review_text.strip():
                review = await judge.review_reply(
                    effective_message,
                    recent_context_for_review,
                    review_text,
                    direction=direction,
                    conversation_judgement=conversation_judgement,
                )
                review_evidence = review.evidence or {}
                paraphrase_issue = bool(
                    review_evidence.get("is_paraphrase")
                    and not review_evidence.get("adds_information")
                )
                unsupported_issue = bool(
                    review_evidence.get("unsupported_assumption")
                )
                clarification_issue = bool(
                    review_evidence.get("needs_clarification")
                )
                incomplete_issue = bool(review_evidence.get("incomplete"))
                meta_commentary_issue = bool(
                    review_evidence.get("meta_commentary")
                )
                off_topic_issue = review_evidence.get("on_topic") is False
                raw_mismatch_types = review_evidence.get("mismatch_types") or []
                if isinstance(raw_mismatch_types, str):
                    raw_mismatch_types = [raw_mismatch_types]
                mismatch_types = set(raw_mismatch_types)
                # pragmatic_mismatch 不能一票否决：它只是复核器的总体判断，
                # 而复核器在这条上并不稳定——同一个草稿连跑三次，实测出现过
                # 第1次 False、第2/3次 True（线上 13:32 那条被误杀的就是它）。
                #
                # 只认「明确错误」的类型：身份暴露、称呼对象错位、把玩笑当真、
                # 语气偏离。这四类都要拦。
                # strategy_mismatch（策略方向不对）不拦：它最宽松，而向群友
                # 提问补全信息（要书名/要关键词/要细节/要类型）恰恰是正确的
                # 接话方式，复核提示词里也写着这种草稿不该被判不匹配。
                pragmatic_issue, soft_pragmatic_note = pragmatic_mismatch_verdict(
                    review_evidence
                )
                if soft_pragmatic_note:
                    # 只记日志不拦：判定不可靠，拦下去就是「被@了没回复」。
                    logger.info(
                        "[语义复核] 复核器标记了 %s，但不属于明确错误类型，本次不拦截",
                        sorted(mismatch_types) or ["(未给出类型)"],
                    )
                if review.available and (
                    paraphrase_issue
                    or unsupported_issue
                    or clarification_issue
                    or incomplete_issue
                    or meta_commentary_issue
                    or off_topic_issue
                    or pragmatic_issue
                ):
                    if "identity_exposure" in mismatch_types:
                        review_label = "暴露身份设定"
                    elif "wrong_addressee" in mismatch_types:
                        review_label = "称呼对象错位"
                    elif "literalized_banter" in mismatch_types:
                        review_label = "把玩笑按字面理解"
                    elif "tone_drift" in mismatch_types:
                        review_label = "语气偏离"
                    elif pragmatic_issue:
                        review_label = "语用意图不匹配"
                    elif paraphrase_issue:
                        review_label = "语义复读"
                    elif unsupported_issue:
                        review_label = "把未确认信息当成事实"
                    elif clarification_issue:
                        review_label = "指代不清，需要澄清"
                    elif incomplete_issue:
                        review_label = "句子不完整"
                    elif meta_commentary_issue:
                        review_label = "元话语"
                    else:
                        review_label = "偏离当前话题"
                    # 检查器给出的自然语言理由只写日志，不回灌给生成模型，
                    # 避免“先澄清/先整理”被模型当作要发给群友的话。
                    review_reason = str(review.reason or "").strip()
                    review_hint = self.reply_generator._build_reply_review_hint(
                        review_evidence
                    )
                    logger.info(
                        "[语义复核] 草稿被判定为%s，要求重新生成：%s",
                        review_label,
                        review_reason or review_hint,
                    )
                    retry_reply = await self.reply_generator.generate(
                        context_prompt=context_prompt,
                        current_message=generation_message,
                        emotional_state=emotional_state,
                        direction=direction,
                        action_plan=action_plan.to_dict() if action_plan else None,
                        session_id=session_id,
                        glossary=glossary,
                        person_aliases=person_aliases,
                        expression_patterns=expression_patterns,
                        conversation_judgement=conversation_judgement,
                        current_message_context=self._reply_situation_fields(
                            session_id,
                            effective_message,
                            conversation_judgement,
                        ),
                        avoid_paraphrase=paraphrase_issue,
                        reply_review_hint=review_hint,
                        persona_prompt=self._persona_prompt_for(group_id),
                        speaking_style=self._speaking_style_for(group_id),
                        group_flavor=self._group_flavor_for(group_id),
                    )
                    # generate() 当前返回包含表情包工具结果的 dict；兼容旧版
                    # 直接返回字符串，避免复读重答分支把 dict 当作文本继续处理。
                    if isinstance(retry_reply, dict):
                        retry_text = retry_reply.get("reply")
                        retry_meme_category = retry_reply.get("meme_category")
                        retry_meme_id = (retry_reply.get("meme_id") or "").strip()
                        retry_meme_called = bool(retry_reply.get("meme_called"))
                    else:
                        retry_text = retry_reply
                        retry_meme_category = None
                        retry_meme_id = ""
                        retry_meme_called = False

                    retry_has_meme_intent = bool(
                        retry_meme_called or retry_meme_category or retry_meme_id
                    )
                    if retry_text is None and not retry_has_meme_intent:
                        logger.info("[复读判断] 重答选择沉默")
                        return
                    # 重答是完整替代结果，不能沿用上一版已经被判定为复读的
                    # 工具调用或 marker；否则可能出现“新文字 + 旧表情包”。
                    reply = retry_text if retry_text is not None else ""
                    tool_meme_category = retry_meme_category
                    tool_meme_id = retry_meme_id
                    tool_meme_called = retry_meme_called

                    retry_review_text = reply
                    if self.meme_manager:
                        retry_review_text, _ = self.meme_manager.strip_directives(
                            retry_review_text
                        )
                    if retry_review_text.strip():
                        retry_failure = ""
                        if self.reply_generator.looks_like_leaked_internal(
                            retry_review_text
                        ):
                            retry_failure = "重答仍是内部话术"
                        elif (
                            direction == "group"
                            and self.reply_generator.looks_like_hollow_ping(
                                retry_review_text
                            )
                        ):
                            retry_failure = "重答仍是空问在场"
                        elif self.reply_generator.looks_like_incomplete(
                            retry_review_text
                        ):
                            retry_failure = "重答仍是残句"
                        else:
                            retry_accepted, retry_failure = (
                                await self._validate_retried_reply(
                                    judge,
                                    effective_message,
                                    recent_context_for_review,
                                    retry_review_text,
                                    direction,
                                    conversation_judgement,
                                )
                            )
                            if retry_accepted:
                                retry_failure = ""

                        if retry_failure:
                            # 兜底短反应（「？」「啥」）已按用户要求去掉：
                            # 重答仍不合格 → 一律沉默，不用无上下文的话术顶上。
                            logger.info(
                                "[语义复核] 重答未通过（%s），放弃本轮回复",
                                retry_failure,
                            )
                            return

            leak_text = reply or ""
            if self.meme_manager:
                leak_text, _ = self.meme_manager.strip_directives(leak_text)
            if leak_text.strip() and (
                self.reply_generator.looks_like_leaked_internal(leak_text)
                or (
                    direction == "group"
                    and (
                        self.reply_generator.looks_like_hollow_ping(leak_text)
                        or self.reply_generator.looks_like_incomplete(leak_text)
                    )
                )
            ):
                # 同上一处：不再用「？」这类短反应顶上，泄漏/残句一律沉默。
                logger.info("[语义复核] 内部话术泄漏或残句，放弃本轮回复")
                return

            if direction == "group" and leak_text.strip():
                now = datetime.now()
                window = float(ReplyGenerator._SELF_RESTATEMENT_WINDOW)
                own_in_window = []
                for item in recent_context_for_review:
                    if not getattr(item, "is_bot", False):
                        continue
                    timestamp = getattr(item, "timestamp", None)
                    if timestamp is None:
                        own_in_window.append(item.content)
                        continue
                    try:
                        delta = (now - timestamp).total_seconds()
                    except Exception:
                        own_in_window.append(item.content)
                        continue
                    if 0 <= delta <= window:
                        own_in_window.append(item.content)
                if self.reply_generator.looks_like_self_restatement(
                    leak_text, own_in_window
                ):
                    logger.info(
                        "[复读] 放弃与自己刚说的话换皮重复：%s",
                        leak_text[:40],
                    )
                    return

            # 表情包选择标记只在内部流转，不能进入群聊文本、记忆或日报。
            meme_category = None
            meme_id = tool_meme_id  # 工具调用优先；下面兜底仍允许 marker 走老路
            marker_requested = False
            if self.meme_manager:
                # 工具调用已经给出 meme_category / meme_id 时，LLM 偶发残留的
                # [[表情:xxx]] marker 也要从 reply 里剥干净，避免重复发图/重复标签。
                raw_reply = reply or ""
                reply, marker_category = self.meme_manager.extract_directive(raw_reply)
                marker_requested = reply != raw_reply or marker_category is not None
                if isinstance(marker_category, str) and marker_category.startswith("@id:"):
                    candidate_id = marker_category[4:]
                    if not meme_id:
                        meme_id = candidate_id
                else:
                    if not tool_meme_called and marker_category is not None:
                        tool_meme_category = marker_category
                # 兜底：解析失败残留的标记（如 LLM 输出了格式外的变体）不能原样发进
                # 群里，剥成普通文字后再继续，避免”[[表情:xxx:yyy”直接出现在聊天里。
                # 同时把半截标记里的分类名抢救回来当作 meme_category，让”想发表情包”
                # 的意图不会因为 LLM 漏写 `]]` 而彻底丢失。
                residue, recovered_category = self.meme_manager.strip_directives(reply)
                if recovered_category and not meme_id and not tool_meme_category:
                    tool_meme_category = recovered_category
                if residue != reply:
                    marker_requested = True
                    logger.warning(
                        "[表情库] 残留标记未解析成功，已剥离并回收分类 %s: %s",
                        recovered_category or "<空>",
                        reply if len(reply) <= 80 else reply[:80] + "...",
                    )
                    reply = residue
                # 工具调用优先：send_meme 已经告诉系统要发图，marker 路径只用来
                # 兜老 LLM 输出；正常情况直接以 tool_use 为准。
                meme_category = tool_meme_category

            # 只有真实工具调用或被剥离的内部标记才算发图请求。
            # meme_category="" 本身可能只是“未指定分类”，不能单独作为依据。
            meme_requested = bool(tool_meme_called or marker_requested)
            if meme_requested:
                candidate, candidate_reason = await self._prepare_automatic_meme(
                    session_id,
                    effective_message,
                    reply,
                    direction,
                    category=meme_category,
                    meme_id=meme_id,
                )
                if candidate:
                    meme_id = str(candidate.get("id") or "")
                    meme_category = str(candidate.get("category") or "")
                else:
                    logger.info("[表情复核] 取消自动发图：%s", candidate_reason)
                    meme_requested = False
                    tool_meme_category = None
                    tool_meme_id = ""
                    tool_meme_called = False
                    meme_category = None
                    meme_id = ""
            has_meme_intent = meme_requested

            # 复读兜底：把群友的原话原样说一遍不如不说。表情包识别摘要会引用
            # 前文原话，短反应档下 LLM 容易直接抓那句引文当自己的发言。
            recent_texts = [
                m.content
                for m in self.context_manager.get_window(session_id).get_recent(12)
                if not m.is_bot
            ]
            if reply and self.reply_generator.is_parroting(reply, recent_texts) and not has_meme_intent:
                logger.info(f"[复读] 放弃回复（复述了群友原话）：{reply[:40]}")
                if direction == "to_bot":
                    self.attention_manager.on_no_reply(group_id, message.sender_id)
                return

            # 兜底：极短回复（≤8 字）只是把对方最后一句的关键词原样重复，
            # 没有补充任何新信息（典型："确实真实""就是真实""对"）。
            # 这种复读群里会被直接当成废话，提前挡掉让 LLM 重答。
            # 注意：LLM 调 send_meme 时偶尔会写几个字尾巴（如"发个"+"调工具"），
            # 复读检测会把尾巴和原话前缀误判，但用户真正要的是图，丢掉整条不可接受。
            # 有图要发就跳过复读检查。
            if reply and recent_texts and not has_meme_intent:
                last_msg = recent_texts[-1].strip()
                if last_msg and self.reply_generator.is_short_echo(reply, last_msg):
                    logger.info(
                        f"[复读] 放弃短复读回（{reply!r} 复读自 {last_msg!r}）"
                    )
                    if direction == "to_bot":
                        self.attention_manager.on_no_reply(group_id, message.sender_id)
                    return

            if reply and not has_meme_intent and self.reply_generator.claims_unseen_media(
                reply, effective_message.content, recent_texts
            ):
                logger.info(
                    "[语义复核] 未看见图却描述画面，放弃回复：%s",
                    reply[:40],
                )
                if direction == "to_bot":
                    self.attention_manager.on_no_reply(group_id, message.sender_id)
                return

            # LLM 调用和模拟打字也会耗时，发送前再复核一次群聊局势。
            if (
                message.message_type == "group"
                and not explicit_directed
                and self._interjection_draft_stale(session_id, decision)
            ):
                logger.info("[发送复核] 生成期间话题已跑远，放弃过期草稿")
                return
            if action_plan:
                cancel, cancel_reason = self.conversation_floor_manager.should_cancel(
                    action_plan,
                    self.context_manager.get_window(session_id).get_recent(30),
                    bot_id=str(self.config.get("qq", {}).get("self_id", "")),
                )
                if cancel:
                    logger.info(f"[发送复核] 生成后放弃回复：{cancel_reason}")
                    return

            # === 过滤回复 ===
            passed, result = (
                (True, "")
                if not reply and meme_requested
                else self.response_filter.filter(reply)
            )
            if not passed:
                logger.info(f"回复被过滤：{result}")
                if direction == "to_bot":
                    self.attention_manager.on_no_reply(group_id, message.sender_id)
                return
            reply = result

            # === 应用错字生成 ===
            typing_config = self.config.get("typing_style", {})
            if reply and typing_config.get("enable_typo_generator", True):
                reply = self.typo_generator.apply_typo(reply)

            # === 发送回复（拆成多条，模拟真人分段发送） ===
            from modules.reply.generator import split_reply_into_messages

            segments = split_reply_into_messages(reply)
            # 先解析「候选引用目标」：对 Bot 说的话必须引用当前正在回答的那条，
            # 不能让模型把旁边的图片或别人的消息填进 reference_message_id。
            # 普通插话仍可用动态判断给出的引用目标。
            quote_id = ""
            quote_reason = REASON_NO_TARGET
            quote_candidate_id = ""
            if direction == "to_bot":
                target_id = str(effective_message_id or message.message_id or "")
            else:
                target_id = str(
                    conversation_judgement.get("reference_message_id")
                    or (action_plan.target_message_id if action_plan else "")
                    or effective_message_id
                    or ""
                )
            recent_window = self.context_manager.get_window(session_id).get_recent(50)
            recent_ids = {
                str(m.message_id or "")
                for m in recent_window
                if m.message_id
            }
            if target_id and target_id in recent_ids and (
                direction == "to_bot"
                or (action_plan and not action_plan.directed)
            ):
                quote_candidate_id = target_id
            elif action_plan and not action_plan.directed and action_plan.target_message_id:
                target_id = str(action_plan.target_message_id)
                if any(
                    not m.is_bot
                    and str(m.message_id or "") != target_id
                    and m.timestamp > action_plan.target_timestamp
                    for m in self.context_manager.get_window(session_id).get_recent(30)
                ):
                    quote_candidate_id = action_plan.target_message_id
            # 「要不要引用」由策略决定，不再是「解析出目标就一定引用」：
            # 只有对方明确在跟爱丽丝说话、或者上下文已经糊了（隔太久 / 群里
            # 刷太快）才引用；紧邻的即时对话不引用，真人不会每条都挂引用。
            if quote_candidate_id:
                quote_cfg = (self.config.get("reply") or {}).get("quote") or {}
                now = datetime.now()
                target_age = None
                for m in recent_window:
                    if str(m.message_id or "") == quote_candidate_id:
                        target_age = max(0.0, (now - m.timestamp).total_seconds())
                        break
                busy_count, busy_speakers = collect_busy_stats(
                    recent_window,
                    now=now,
                    window_seconds=int(quote_cfg.get("busy_window_seconds", 30) or 30),
                )
                quote_decision = decide_quote(
                    direction,
                    quote_candidate_id,
                    enabled=bool(quote_cfg.get("enabled", True)),
                    always=bool(quote_cfg.get("always", False)),
                    target_age_seconds=target_age,
                    recent_message_count=busy_count,
                    recent_speaker_count=busy_speakers,
                    stale_seconds=int(quote_cfg.get("stale_seconds", 60) or 60),
                    busy_message_count=int(quote_cfg.get("busy_message_count", 5) or 5),
                    busy_speaker_count=int(quote_cfg.get("busy_speaker_count", 2) or 2),
                )
                quote_reason = quote_decision.reason
                if quote_decision.quote:
                    quote_id = quote_candidate_id
            logger.info(
                "[引用] %s 引用=%s 原因=%s 目标=%s",
                self.personality.name,
                "是" if quote_id else "否",
                quote_reason,
                quote_id or quote_candidate_id or "-",
            )
            sent_segments = []
            first_sent_message_id = ""
            meme_sent = False
            meme_item = None
            # 已通过发送前复核并开始调用平台发送接口；新消息不再取消这条
            # 已经出站的回复，避免分段回复被截成半句。
            decision["sending_started"] = True
            try:
                for i, seg in enumerate(segments):
                    if i > 0 and action_plan:
                        cancel, cancel_reason = self.conversation_floor_manager.should_cancel(
                            action_plan,
                            self.context_manager.get_window(session_id).get_recent(30),
                            bot_id=str(self.config.get("qq", {}).get("self_id", "")),
                        )
                        if cancel:
                            logger.info(f"[分段复核] 停止剩余消息：{cancel_reason}")
                            break
                    send_with_id = getattr(
                        self.qq_adapter, "send_message_with_id", None
                    )
                    if callable(send_with_id):
                        success, outbound_message_id = await send_with_id(
                            session_id,
                            seg,
                            reply_to_id=(quote_id if i == 0 else ""),
                        )
                    else:
                        success = await self.qq_adapter.send_message(
                            session_id,
                            seg,
                            reply_to_id=(quote_id if i == 0 else ""),
                        )
                        outbound_message_id = str(
                            getattr(self.qq_adapter, "last_sent_message_id", "") or ""
                        )
                    if success:
                        sent_segments.append(seg)
                        if not first_sent_message_id:
                            first_sent_message_id = str(outbound_message_id or "")
                        logger.info(
                            f"[回复段{i+1}/{len(segments)}] {self.personality.name}：{seg[:50]}"
                        )
                        # 段间延迟，模拟真人打字停顿
                        if i < len(segments) - 1:
                            await asyncio.sleep(random.uniform(0.6, 2.0))
                    else:
                        # 保持分段顺序；前一段失败后继续发后一段会显得语义残缺。
                        break

                # 文本完整发送后再发图，避免一条回复被拆成“半句文字 + 表情”。
                text_complete = len(sent_segments) == len(segments)
                if meme_requested and text_complete:
                    meme_result = await self.send_meme(
                        session_id,
                        meme_id=meme_id,
                        category=meme_category,
                        reply_to_id=(quote_id if not segments else ""),
                        # 这是模型在回复过程中主动选择的自动发图，必须经过
                        # auto_send_enabled 闸门；Web 手动发送仍使用 automatic=False。
                        automatic=True,
                    )
                    meme_sent = bool(meme_result.get("success"))
                    meme_item = meme_result.get("item")
                    if meme_sent and not first_sent_message_id:
                        # 纯表情包回复也必须有真实消息 ID；否则下一条群友
                        # 回复这张图时，目标判断器无法建立“回复了 Bot”的关系。
                        first_sent_message_id = str(
                            meme_result.get("message_id") or ""
                        )
                    if not meme_sent:
                        logger.info("[表情库] 本轮没有可发送的表情：%s", meme_result.get("error", "未知原因"))
            finally:
                # 任务可能在段间被新的"对我说"消息取消；已经发到群里的内容
                # 必须记录状态和上下文（全部是同步操作，取消中也能安全执行），
                # 否则 bot 会忘记自己刚说过的话，下一条回复可能重复或矛盾。
                if sent_segments or meme_sent:
                    sent_reply = "".join(sent_segments)
                    if meme_sent:
                        meme_label = (meme_item or {}).get("category", "表情")
                        sent_reply = f"{sent_reply} [发送表情包：{meme_label}]".strip()
                        logger.info(f"[回复] {self.personality.name}：{sent_reply[:50]}……")

                    # Bot回复后状态更新（真实概率：高概率的@/回复不触发冷却，对话可延续）
                    self.speaking_decider.on_bot_reply(
                        session_id,
                        group_id,
                        probability=probability,
                        user_id=effective_message.sender_id,
                    )

                    # 添加回复到上下文
                    self.context_manager.add_message(
                        session_id=session_id,
                        sender_id=self.config.get("qq", {}).get("self_id", ""),
                        sender_name=self.personality.name,
                        content=sent_reply,
                        is_bot=True,
                        message_id=first_sent_message_id,
                        reply_to_id=(quote_id or effective_message.message_id),
                        reply_to_qq=effective_message.sender_id,
                    )

                    # bot 的回复也写入长期记忆，让会话历史两侧完整
                    self._store_bot_memory(
                        session_id,
                        sent_reply,
                        message_id=first_sent_message_id,
                        reply_to_id=(quote_id or effective_message.message_id),
                        reply_to_qq=effective_message.sender_id,
                        quoted=bool(quote_id),
                        quote_reason=quote_reason,
                    )
                    self._store_group_analysis_bot_message(session_id, sent_reply)
                    awareness = getattr(self, "session_awareness", None)
                    if awareness:
                        awareness.mark_sent(
                            session_id,
                            effective_message.sender_id,
                            effective_message.content,
                        )

            if not sent_segments and not meme_sent:
                logger.error("回复发送失败")
                if direction == "to_bot":
                    self.attention_manager.on_no_reply(group_id, message.sender_id)
                return


            # 疲劳收尾只在主回复完整发送后考虑；成功后重置，避免连续多轮重复说“先走了”。
            if (
                len(sent_segments) == len(segments)
                and (meme_category is None or meme_sent)
                and self.fatigue_manager.should_close_conversation(session_id)
            ):
                closing_msg = self.fatigue_manager.get_closing_message()
                closing_sent = await self.qq_adapter.send_message(
                    session_id, closing_msg
                )
                if closing_sent:
                    self.context_manager.add_message(
                        session_id=session_id,
                        sender_id=self.config.get("qq", {}).get("self_id", ""),
                        sender_name=self.personality.name,
                        content=closing_msg,
                        is_bot=True,
                    )
                    self.fatigue_manager.get_state(session_id).reset()
                    logger.info(f"[疲劳] {closing_msg}")
                    # 疲劳收尾消息同样入历史
                    self._store_bot_memory(session_id, closing_msg)
                    self._store_group_analysis_bot_message(session_id, closing_msg)

        except asyncio.CancelledError:
            # 被更新的"对我说"消息取代，静默退出
            logger.debug(f"回复任务已取消：{session_id}")
            raise
        except Exception as e:
            logger.error(f"组织或发送回复时出错：{e}", exc_info=True)
        finally:
            # 释放会话锁：只有自己仍是当前登记的任务才移除，避免误删被更新的任务
            if self._reply_tasks.get(session_id) is asyncio.current_task():
                self._reply_tasks.pop(session_id, None)
                self._reply_task_decisions.pop(session_id, None)

    async def _enrich_context_message(
        self,
        message: Message,
        directed: bool,
        archive_task: asyncio.Task | None = None,
    ) -> None:
        """后台增强富媒体，并原位更新已经进入滑动窗口的那条消息。

        archive_task 是这条消息的群日报归档写入任务。识别成功后要把真实
        描述回填进归档：归档是在增强之前写的，那时只能拿到「看不清画面」
        占位符，不回填的话日报和面板里永远是占位符。
        """
        original_content = message.content
        conversation_context = self._build_image_conversation_context(message)
        group_image_urls = self._collect_group_image_urls(message)
        await self.qq_adapter.enrich_message(
            message,
            directed=directed,
            conversation_context=conversation_context,
            group_image_urls=group_image_urls,
        )
        if message.content != original_content:
            self.context_manager.update_message_content(
                message.session_id,
                message.message_id,
                message.content,
            )
            logger.debug("[富媒体] %s", message.content[:120])
            await self._backfill_group_analysis_content(message, archive_task)

    async def _backfill_group_analysis_content(
        self,
        message: Message,
        archive_task: asyncio.Task | None = None,
    ) -> None:
        """识别完成后把真实画面描述回填到群日报归档正文。"""
        if not getattr(message, "rich_type", ""):
            return
        storage = getattr(self, "memory_storage", None)
        if storage is None:
            return
        if archive_task is not None:
            # 必须等原始记录先落库，否则回填写不到任何行。
            try:
                await archive_task
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
        content = (message.content or message.outer_text or "").strip()
        if not content:
            return
        content = f"{content} [{message.rich_type}]".strip()
        try:
            await storage.update_group_analysis_message_content(
                message.session_id,
                str(message.message_id or ""),
                content[:2000],
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("群日报消息描述回填失败：%s", exc)

    def _record_media_trail(self, message: Message) -> None:
        """记录消息轨迹（时间/sender/是否纯图片/图片url+file），用于判断连续连图。

        file 用于图片 URL 直连失败时走 NapCat get_image 取本地文件兜底。
        """
        try:
            sid = message.session_id
            is_pure_image = message.rich_only and message.rich_type in ("image", "mface")
            url = ""
            file = ""
            if is_pure_image:
                for seg in message.segments:
                    if seg.type in ("image", "mface"):
                        url = seg.url or url
                        file = seg.file or seg.file_id or file
                        break
            trail = self._media_trail.setdefault(sid, deque(maxlen=self._media_trail_limit))
            trail.append({
                "ts": time.time(),
                "sender_id": message.sender_id,
                "is_image": is_pure_image,
                "url": url,
                "file": file,
                "message_id": message.message_id,
            })
        except Exception as e:
            logger.debug("记录媒体轨迹失败：%s", e)

    def _collect_group_image_urls(self, message: Message) -> list[dict]:
        """取当前图片消息之前、同一人连续发的纯图片（URL+file，相邻间隔≤60s）。

        从轨迹中往回扫：同 sender 的纯图片且与前一条间隔在窗口内 → 收进组；
        遇到不同 sender / 非图片 / 超窗 → 停止（严格连续）。返回时间正序。
        """
        if not (self.config.get("image", {}).get("group_enabled", True)):
            return []
        trail = self._media_trail.get(message.session_id)
        if not trail:
            return []
        interval = float(self.config.get("image", {}).get("group_interval_seconds", 60))
        cap = int(self.config.get("image", {}).get("group_max_images", 4)) - 1  # 除当前图
        now = time.time()
        sender = message.sender_id
        current_msg_id = getattr(message, "message_id", "") or ""
        collected: list[dict] = []
        for entry in reversed(list(trail)):
            # 跳过当前这条消息本身（快路径已把它写入轨迹末尾）
            if entry.get("message_id") and current_msg_id and entry["message_id"] == current_msg_id:
                continue
            if entry["sender_id"] != sender:
                break
            if not entry["is_image"] or not entry["url"]:
                break
            # 相邻间隔：该条目与其后一条（或当前消息）的时间差超过窗口则视为断组
            if now - entry["ts"] > interval:
                break
            collected.append({"url": entry["url"], "file": entry.get("file", "")})
            if len(collected) >= cap:
                break
            now = entry["ts"]  # 向前推移，判断下一条与前一条的间隔
        collected.reverse()  # 时间正序
        if collected:
            logger.debug("[连图] 当前图前收集 %d 张组图：%s", len(collected), [c["url"] for c in collected])
        return collected

    def _build_image_conversation_context(self, message: Message) -> str:
        """取当前图片消息相关的前后对话，供视觉模型判断图片/表情包的意图。

        引用关系是关键：群友引用一张图说"这是好事啊"，视觉模型若不知道
        "谁发的图、谁引用了图说了什么"，会把图的意图错安到引用者头上
        （把引用者的话当成图的内容）。因此这里额外提供：
        1. 发图人（当前图片是谁、什么时候发的；若它引用了别的消息一并说明）；
        2. 窗口里引用/回复了这张图的消息：`X 引用了这张图，说：...`；
        3. 最近对话带引用标记，帮助模型分清每条话是谁说的。
        """
        try:
            window = self.context_manager.get_window(message.session_id)
            recent = window.get_recent(12)
            current_id = getattr(message, "message_id", "") or ""
            self_id = str(self.config.get("qq", {}).get("self_id", ""))

            # 当前图片在窗口里对应消息的时间（Message 本身不带 timestamp）
            now = datetime.now()
            for m in recent:
                if current_id and str(m.message_id or "") == str(current_id):
                    now = m.timestamp
                    break

            # 改名归一：同一 QQ 号在窗口内改群名片时，统一到最近一次昵称，并附尾号绑定身份
            id_to_names: dict[str, set] = {}
            latest_name: dict[str, str] = {}
            for m in recent:
                if not m.sender_id or m.is_bot:
                    continue
                id_to_names.setdefault(m.sender_id, set()).add(m.sender_name)
                latest_name[m.sender_id] = m.sender_name  # recent 时间正序，覆盖后为最新
            renamed_ids = {i for i, ns in id_to_names.items() if len(ns) > 1}

            def display(m) -> str:
                if m.is_bot:
                    return "爱丽丝"
                sid = m.sender_id
                name = latest_name.get(sid, m.sender_name) or sid
                if sid and sid in renamed_ids:
                    return f"{name}({sid[-4:]})"
                return name

            def display_by_id(sid: str) -> str:
                if sid and self_id and str(sid) == self_id:
                    return self.personality.name
                name = latest_name.get(str(sid), "")
                if sid and sid in renamed_ids:
                    return f"{name}({sid[-4:]})"
                return name or str(sid)

            def quoted_target(m) -> str:
                """返回某条消息引用的对象描述：窗口内能找到内容就给内容，否则给昵称。"""
                qid = getattr(m, "reply_to_id", None)
                qqq = getattr(m, "reply_to_qq", None)
                if qid:
                    for other in recent:
                        if other is not m and str(other.message_id or "") == str(qid):
                            return f"{display(other)}：{other.content[:40]}"
                if qqq:
                    name = display_by_id(str(qqq))
                    if name:
                        return name
                return ""

            lines: list[str] = []
            # 1. 最近对话（当前图片之前，时间正序，最多6条），带引用标记
            recent_list = list(recent)
            cur_index = None
            for i, m in enumerate(recent_list):
                if current_id and m.message_id and str(m.message_id) == str(current_id):
                    cur_index = i
                    break
                if not current_id and m.sender_id == message.sender_id and m.content == message.content:
                    cur_index = i
                    break
            if cur_index is None:
                cur_index = len(recent_list)  # 找不到当前图时退化为取全部
            for m in recent_list[max(0, cur_index - 6):cur_index]:
                seg = m.content[:80]
                tgt = quoted_target(m)
                if tgt:
                    seg = f"{seg}（回复：{tgt}）"
                lines.append(f"[{m.timestamp.strftime('%H:%M')}] {display(m)}：{seg}")

            # 2. 当前图片：发图人 + 时间；若它引用了别的消息，一并说明
            sender_name = (message.sender_name or message.sender_id or "未知用户")
            header = f"[{now.strftime('%H:%M')}] {sender_name} 发来这张图"
            tgt = quoted_target(message)
            if tgt:
                header += f"，回复的是：{tgt}"
            lines.append(header)

            # 3. 谁引用了这张图（窗口内 reply_to_id == 当前图 id），时间正序
            for m in recent:
                if not current_id or str(m.reply_to_id or "") != str(current_id):
                    continue
                if str(m.message_id or "") == current_id:
                    continue
                lines.append(
                    f"[{m.timestamp.strftime('%H:%M')}] {display(m)} 引用了这张图，说：{m.content[:60]}"
                )

            return "\n".join(lines)
        except Exception as e:
            logger.debug("构建图片对话上下文失败：%s", e)
            return ""

    def _is_reply_to_bot(self, message: Message) -> bool:
        """检查消息是否引用了 Bot；名字/昵称提及由触发检测器单独处理。"""
        if message.reply_to_qq:
            self_id = str(self.config.get("qq", {}).get("self_id", ""))
            if self_id and str(message.reply_to_qq) == self_id:
                return True
        return False

    def _is_continuing_conversation(self, message: Message) -> bool:
        """判断消息是否自然延续了 bot 与同一用户的最近一次真实对话。"""
        if message.message_type == "private":
            return True

        self_id = str(self.config.get("qq", {}).get("self_id", ""))
        quoted_bot = (
            bool(message.reply_to_qq)
            and bool(self_id)
            and str(message.reply_to_qq) == self_id
        )
        talking_to_others = (
            bool(message.mentioned_others)
            or (bool(message.reply_to_qq) and not quoted_bot)
        )
        return (
            not talking_to_others
            and not message.mentioned_me
            and self.speaking_decider.is_conversation_with(
                message.session_id, message.sender_id
            )
        )

    # 个人信息关键词 - 出现时消息有较高记忆价值
    # （在模块级构建：类体内的列表推导访问不到同级类变量）
    _FIRST_PERSON = FIRST_PERSON_PRONOUNS
    _PERSONAL_KEYWORDS = PERSONAL_KEYWORDS

    # 群里转发的领取口令/拉人广告：文本是模板，不代表发送者本人，
    # 既没有记忆价值也会稀释画像素材。
    _PROMO_MARKERS = ("复制粘贴", "口令接取", "农友钱", "扫码领取", "点击领取")

    @classmethod
    def _is_promo_text(cls, content: str) -> bool:
        """判断是否是转发的领取口令/推广模板文本。"""
        text = content or ""
        if "复制粘贴" in text and ("口令" in text or "接取" in text):
            return True
        if any(marker in text for marker in cls._PROMO_MARKERS[1:]):
            return True
        return "【" in text and "价值" in text and "领取" in text

    async def _restore_recent_context(
        self, session_id: str, current_message_id: str = ""
    ) -> None:
        """从 SQLite 恢复重启前仍有效的近期对话到工作记忆窗口。

        SQLite 里的 episodic 记录不是完整聊天日志，只恢复其中已经被长期
        记忆筛选留下的消息；窗口仍以当前配置的消息数和时间范围为上限。
        """
        if not getattr(self, "long_term_memory_enabled", True):
            return
        if not self.memory_storage or not self.context_manager:
            return

        window = self.context_manager.get_window(session_id)
        if window.restored_from_storage:
            return
        # 先标记，避免同一会话的并发首条消息重复恢复。
        window.restored_from_storage = True

        restore_limit = max(0, self.context_manager.max_messages - 1)
        if restore_limit <= 0:
            return

        try:
            rows = await self.memory_storage.get_session_messages(
                session_id,
                limit=restore_limit * 4,  # 较大的取样窗口，供下面过滤“仅上下文”与低价值
            )
            # max_age 为 None 表示不按时间淘汰（context_max_age_hours <= 0）。
            cutoff = (
                datetime.now() - window.max_age if window.max_age is not None else None
            )
            restored_count = 0
            for memory in rows:  # 数据库按新到旧；头插后自然变成时间正序
                if cutoff is not None and memory.created_at < cutoff:
                    break
                meta = memory.metadata or {}
                # 只恢复「有实义内容」的消息；纯应声/仅上下文的历史不是一个
                # 可衔接的对话，跳过它们。仅保留显式 @/回复的关系消息，供
                # 目标判断延续指向，避免重启后丢掉“上一条 @ 了谁”的证据。
                relationship_only = bool(meta.get("relationship_only"))
                if (
                    (meta.get("profile_context_only") and not relationship_only)
                    or (not meta.get("meaningful") and not relationship_only)
                ):
                    continue
                message_id = str(meta.get("message_id") or "")
                if current_message_id and message_id == str(current_message_id):
                    continue

                bot_name = getattr(self.personality, "name", "爱丽丝")
                sender_name = str(
                    meta.get("sender_name")
                    or (bot_name if meta.get("is_bot") else "历史用户")
                )
                content = (memory.content or "").strip()
                prefix = f"{sender_name}："
                if content.startswith(prefix):
                    content = content[len(prefix):].strip()
                if not content:
                    continue

                self.context_manager.prepend_message(
                    session_id=session_id,
                    sender_id=str(meta.get("sender_id") or ""),
                    sender_name=sender_name,
                    content=content,
                    is_bot=bool(meta.get("is_bot")),
                    message_id=message_id,
                    reply_to_id=meta.get("reply_to_id"),
                    reply_to_qq=meta.get("reply_to_qq"),
                    quoted_content=str(meta.get("quoted_content") or ""),
                    mentioned_user_ids=meta.get("mentioned_user_ids") or [],
                    directed_to_bot=bool(meta.get("directed_to_bot")),
                    conversation_target=str(meta.get("conversation_target") or ""),
                    conversation_intent=str(meta.get("conversation_intent") or ""),
                    conversation_confidence=float(
                        meta.get("conversation_confidence") or 0.0
                    ),
                    conversation_reason=str(meta.get("conversation_reason") or ""),
                    timestamp=memory.created_at,
                )
                restored_count += 1
                if restored_count >= restore_limit:
                    break
        except Exception as exc:
            # 恢复失败不能阻塞当前消息；下次新建窗口时仍可再尝试。
            window.restored_from_storage = False
            logger.debug("恢复近期记忆失败：%s", exc)

    def _store_group_analysis_message(
        self, message: Message, session_id: str
    ) -> asyncio.Task | None:
        """保存完整群聊流水，供日报使用，不进入普通记忆链路。

        返回实际写入的任务：视觉识别完成后要等它落库，才能回填真实描述。
        """
        config = getattr(self, "_group_analysis_config", {}) or {}
        if not config.get("enabled", True) or message.message_type != "group":
            return None
        content = (message.content or message.outer_text or "").strip()
        if message.rich_type:
            content = f"{content} [{message.rich_type}]".strip()
        if not content:
            return None
        message_id = str(message.message_id or "").strip()
        if not message_id:
            message_id = f"{message.sender_id}-{time.time_ns()}"
        memory = Memory(
            content=content[:2000],
            memory_type="group_analysis",
            importance=0.05,
            source_session=session_id,
            metadata={
                "message_id": message_id,
                "sender_id": message.sender_id,
                "sender_name": message.sender_name,
                "is_bot": False,
                "reply_to_id": message.reply_to_id,
                "reply_to_qq": message.reply_to_qq,
                # 引用的原文单独存，不混进正文
                "quoted_content": (message.quoted_content or "")[:200],
                "mentioned_user_ids": list(message.mentioned_user_ids or []),
                "mentioned_others": list(message.mentioned_others or []),
            },
        )

        async def _save():
            try:
                await self.memory_storage.store_group_analysis_message(memory)
            except Exception as exc:
                logger.debug("群日报消息保存失败：%s", exc)

        task = self._track_memory_task(_save())
        self._group_analysis_write_tasks.add(task)
        task.add_done_callback(self._group_analysis_write_tasks.discard)
        return task

    def _store_group_analysis_bot_message(self, session_id: str, content: str) -> None:
        """保存 Bot 群消息到日报流水，但不把 Bot 计入群友统计。"""
        config = getattr(self, "_group_analysis_config", {}) or {}
        if not config.get("enabled", True) or not str(session_id).startswith("group_"):
            return
        content = (content or "").strip()
        if not content:
            return
        self_id = str(self.config.get("qq", {}).get("self_id", ""))
        memory = Memory(
            content=content[:2000],
            memory_type="group_analysis",
            importance=0.05,
            source_session=session_id,
            metadata={
                "message_id": f"bot-{time.time_ns()}",
                "sender_id": self_id,
                "sender_name": self.personality.name,
                "is_bot": True,
            },
        )

        async def _save():
            try:
                await self.memory_storage.store_group_analysis_message(memory)
            except Exception as exc:
                logger.debug("机器人群日报消息保存失败：%s", exc)

        task = self._track_memory_task(_save())
        self._group_analysis_write_tasks.add(task)
        task.add_done_callback(self._group_analysis_write_tasks.discard)

    async def _wait_group_analysis_writes(self) -> None:
        """日报读取前等待已进入队列的群消息写入，避免漏掉最近几条。"""
        tasks = [task for task in self._group_analysis_write_tasks if not task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def trigger_group_analysis(
        self, session_id: str, days: int = 1, report_date: str = ""
    ) -> dict:
        """供 Dashboard 调用的手动日报入口；群内消息不再触发日报。

        report_date 传 "YYYY-MM-DD" 时，按指定自然日重新分析并补发该日报告；
        不传时固定分析今天。
        """
        session_id = str(session_id or "").strip()
        if not session_id.startswith("group_"):
            return {"success": False, "error": "只能分析群聊会话"}
        # 校验这个群真实存在（有记忆或活跃窗口），避免对不存在的 group 误触发
        # 后向该群发送“素材不足”等群内消息。
        if (
            not self.context_manager
            or session_id not in self.context_manager._windows
        ):
            try:
                exists = await self.memory_storage.get_session_messages(
                    session_id, limit=1
                )
            except Exception:
                exists = []
            if not exists:
                return {"success": False, "error": "该群没有可分析的会话记录"}
        config = getattr(self, "_group_analysis_config", {}) or {}
        if not config.get("enabled", True):
            return {"success": False, "error": "群聊日报功能目前没有开启"}
        current = self._group_analysis_tasks.get(session_id)
        if current and not current.done():
            return {"success": False, "error": "这个群的日报还在整理中"}
        # 日报固定分析自然日，不再允许按滚动 N 天回看。
        days = 1
        report_date = str(report_date or "").strip()
        trigger = Message(
            message_id="",
            message_type="group",
            sender_id="",
            sender_name="",
            group_id=session_id.removeprefix("group_"),
        )
        started = await self._start_group_analysis(
            trigger, days, automatic=False, send_ack=False, report_date=report_date
        )
        if not started:
            return {"success": False, "error": "日报任务未能启动"}
        return {
            "success": True,
            "session": session_id,
            "days": days,
            "report_date": report_date or "today",
        }

    async def _start_group_analysis(
        self,
        message: Message,
        days: int,
        automatic: bool = False,
        send_ack: bool = True,
        report_date: str = "",
    ) -> bool:
        """启动单群日报任务；同一群同时只允许一个分析任务。"""
        session_id = message.session_id
        config = getattr(self, "_group_analysis_config", {}) or {}
        if not config.get("enabled", True):
            if not automatic and send_ack and self.qq_adapter:
                await self.qq_adapter.send_message(session_id, "群聊日报功能目前没有开启")
            return False
        current = self._group_analysis_tasks.get(session_id)
        if current and not current.done():
            if not automatic and send_ack and self.qq_adapter:
                await self.qq_adapter.send_message(session_id, "这群的日报还在整理中，稍等一下")
            return False
        if not automatic and send_ack and self.qq_adapter:
            await self.qq_adapter.send_message(
                session_id, "收到，正在整理今天的群聊，等我一会儿～"
            )

        task = asyncio.create_task(
            self._run_group_analysis(
                session_id, days, automatic=automatic, report_date=report_date
            )
        )
        self._group_analysis_tasks[session_id] = task

        def _cleanup(done_task, session=session_id):
            if self._group_analysis_tasks.get(session) is done_task:
                self._group_analysis_tasks.pop(session, None)

        task.add_done_callback(_cleanup)
        return True

    async def _run_group_analysis(
        self,
        session_id: str,
        days: int,
        automatic: bool = False,
        report_date: str = "",
    ) -> None:
        """读取完整群聊流水、生成日报并保存/发送。"""
        config = getattr(self, "_group_analysis_config", {}) or {}
        try:
            await self._wait_group_analysis_writes()
            now = datetime.now()
            target_date = None
            report_label = "今日"
            try:
                target_date = datetime.strptime(str(report_date or ""), "%Y-%m-%d")
                report_label = f"{target_date.strftime('%m-%d')}"
            except ValueError:
                target_date = None
            if target_date is not None:
                since = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
                until = since + timedelta(days=1)
            else:
                since = now.replace(hour=0, minute=0, second=0, microsecond=0)
                until = now + timedelta(seconds=1)
            messages = await self.memory_storage.get_group_analysis_messages(
                session_id,
                since=since,
                until=until,
                limit=config.get("max_messages", 500),
            )
            usable_count = len(GroupDailyAnalysis.human_messages(messages))
            min_messages = config.get("min_messages", 10)
            if usable_count < min_messages:
                if not automatic and self.qq_adapter:
                    await self.qq_adapter.send_message(
                        session_id,
                        f"今天只有 {usable_count} 条可分析的群友发言，至少需要 {min_messages} 条。",
                    )
                logger.info(
                    "[群日报] %s 素材不足：%d/%d",
                    session_id,
                    usable_count,
                    min_messages,
                )
                return

            provider = self._get_provider_for_role("group_analysis")
            report = await GroupDailyAnalysis.analyze(
                messages,
                provider=provider,
                max_chars=config.get("max_prompt_chars", 24000),
                max_topics=config.get("max_topics", 5),
                max_unhinged_quotes=config.get("max_unhinged_quotes", 4),
                unhinged_min_score=config.get("unhinged_min_score", 75),
                max_titles=config.get("max_titles", 5),
                max_tokens=config.get("max_tokens", 2400),
                retries=config.get("retries", 2),
                bot_name=getattr(getattr(self, "personality", None), "name", "爱丽丝"),
                bot_persona=(
                    self.personality.build_persona_prompt()
                    if getattr(self, "personality", None)
                    else ""
                ),
            )
            report_text = GroupDailyAnalysis.render_report(
                report,
                report_label=report_label,
                max_chars=config.get("max_report_chars", 3000),
            )
            if target_date is not None:
                report_date_str = report_date
            else:
                report_date_str = now.strftime("%Y-%m-%d")
            report_memory = Memory(
                content=report_text,
                memory_type="group_report",
                importance=0.7,
                source_session=session_id,
                tags=["群日报"],
                metadata={
                    "kind": "group_daily_analysis",
                    "report_date": report_date_str,
                    "days": 1,
                    "message_count": report["statistics"].get("message_count", 0),
                    "participant_count": report["statistics"].get("participant_count", 0),
                    "analysis_error": report.get("analysis_error", ""),
                },
            )
            await self.memory_storage.store_group_analysis_report(report_memory)
            should_send = (not automatic) or config.get("send_report", True)
            send_mode = "none"
            if should_send and self.qq_adapter:
                avatar_fetcher = getattr(self.qq_adapter, "fetch_user_avatar", None)
                if config.get("avatars_enabled", True) and callable(avatar_fetcher):
                    async def _fetch_avatar(sender_id: str):
                        return await avatar_fetcher(
                            sender_id,
                            timeout=config.get("avatar_timeout", 6),
                        )

                    report["avatars"] = await GroupDailyAnalysis.fetch_avatars(
                        report,
                        _fetch_avatar,
                        Path(__file__).resolve().parent
                        / "data"
                        / "group_analysis"
                        / "avatars",
                        max_count=config.get("avatar_max_count", 12),
                        cache_days=config.get("avatar_cache_days", 7),
                    )
                report_format = str(config.get("report_format") or "image").strip().lower()
                send_image = getattr(self.qq_adapter, "send_image", None)
                send_markdown = getattr(self.qq_adapter, "send_markdown", None)
                send_markdown_image = getattr(
                    self.qq_adapter, "send_markdown_with_image", None
                )
                sent_as_image = False
                sent_as_markdown_image = False
                if report_format == "markdown_image" and callable(send_markdown_image):
                    # 文字 + 一张图，图用素材库引用（qqbot-media://，90 天滑动
                    # 有效，官方发送时会转存）。不用图文卡片：卡片的 pic_url
                    # 必须是 https，而素材库的预览链接只有 1 小时有效期，
                    # 卡片挂久了图会裂。
                    image_bytes = GroupDailyAnalysis.render_report_image(
                        report, report_label=report_label
                    )
                    if image_bytes:
                        try:
                            width, height = GroupDailyAnalysis.fit_markdown_image_size(
                                image_bytes
                            )
                            md_image_ok, _ = await send_markdown_image(
                                session_id,
                                image_bytes,
                                GroupDailyAnalysis.render_report_header(
                                    report, report_label
                                ),
                                purpose=f"group_report:{session_id}",
                                alt="群聊日报",
                                width=width,
                                height=height,
                                keep=3,
                            )
                            sent_as_markdown_image = bool(md_image_ok)
                        except Exception as md_img_exc:
                            logger.warning(
                                "[群日报] Markdown 带图发送失败，回退文本：%s", md_img_exc
                            )
                elif report_format in ("image", "both") and callable(send_image):
                    image_bytes = GroupDailyAnalysis.render_report_image(
                        report, report_label=report_label
                    )
                    if image_bytes:
                        try:
                            sent_as_image = bool(await send_image(session_id, image_bytes))
                        except Exception as image_exc:
                            logger.warning("[群日报] 图片发送失败，回退文本：%s", image_exc)
                # 图片没发出去时 Markdown 就是文本那条命；格式明确要 markdown/both
                # 时也照发。NapCat 适配器没有 send_markdown，这里会自然落到纯文本。
                want_markdown = report_format in ("markdown", "both") or not (
                    sent_as_image or sent_as_markdown_image
                )
                markdown_sent = False
                if want_markdown and callable(send_markdown):
                    markdown_text = GroupDailyAnalysis.render_report_markdown(
                        report,
                        report_label=report_label,
                        max_chars=config.get("max_report_chars", 3000),
                    )
                    try:
                        markdown_sent = bool(await send_markdown(session_id, markdown_text))
                    except Exception as md_exc:
                        logger.warning("[群日报] Markdown 发送失败，回退纯文本：%s", md_exc)
                if sent_as_markdown_image:
                    send_mode = "markdown_image"
                elif sent_as_image:
                    send_mode = "image+markdown" if markdown_sent else "image"
                elif markdown_sent:
                    send_mode = "markdown"
                elif await self.qq_adapter.send_message(session_id, report_text):
                    send_mode = "text_fallback"
            logger.info(
                "[群日报] %s 完成：%d 条消息、%d 人、发送=%s、格式=%s",
                session_id,
                report["statistics"].get("message_count", 0),
                report["statistics"].get("participant_count", 0),
                should_send,
                send_mode,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("[群日报] %s 生成失败：%s", session_id, exc, exc_info=True)
            if not automatic and self.qq_adapter:
                await self.qq_adapter.send_message(session_id, "群日报生成失败了，具体错误已记到日志里")

    @staticmethod
    def _parse_clock_minute(text: str) -> int | None:
        """把 'HH:MM' 解析成当天第几分钟；格式不对返回 None。"""
        try:
            hour, minute = (int(part) for part in str(text).strip().split(":", 1))
        except (TypeError, ValueError):
            return None
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour * 60 + minute

    @classmethod
    def _analysis_time_matches(cls, now: datetime, value: str) -> bool:
        text = str(value or "").strip()
        if "-" in text:
            # 窗口写法 "HH:MM-HH:MM"：在窗口内每天随机取一个固定分钟。
            # 每天同一时刻准时发日报是典型的机器人特征，随机化能打散这一点。
            start_text, _, end_text = text.partition("-")
            start = cls._parse_clock_minute(start_text)
            end = cls._parse_clock_minute(end_text)
            if start is None or end is None:
                return False
            if end < start:
                end += 24 * 60
            offset = random.Random(now.strftime("%Y%m%d")).randrange(0, end - start + 1)
            target = (start + offset) % (24 * 60)
        else:
            target = cls._parse_clock_minute(text)
            if target is None:
                return False
        current = now.hour * 60 + now.minute
        return 0 <= current - target <= 6

    async def _maybe_group_analysis(self) -> None:
        """在配置时间窗口内为有素材的群自动生成日报。"""
        config = getattr(self, "_group_analysis_config", {}) or {}
        if not config.get("enabled", True) or not config.get("auto_enabled", True):
            return
        now = datetime.now()
        if not any(
            self._analysis_time_matches(now, value)
            for value in config.get("auto_times", ["22:30-23:30"])
        ):
            return
        since = now.replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            sessions = await self.memory_storage.get_group_analysis_sessions(since=since)
        except Exception as exc:
            logger.debug("[群日报] 获取自动分析群失败：%s", exc)
            return
        report_date = now.strftime("%Y-%m-%d")
        for item in sessions:
            session_id = str(item.get("session") or "")
            if not session_id.startswith("group_"):
                continue
            if int(item.get("message_count") or 0) < config.get("min_messages", 10):
                continue
            current = self._group_analysis_tasks.get(session_id)
            if current and not current.done():
                continue
            try:
                existing = await self.memory_storage.get_group_analysis_report(
                    session_id, report_date
                )
            except Exception:
                existing = None
            if existing:
                continue
            # 自动任务没有触发消息对象，构造一个最小的会话载体即可复用启动逻辑。
            trigger = Message(
                message_id="",
                message_type="group",
                sender_id="",
                sender_name="",
                group_id=session_id.removeprefix("group_"),
            )
            await self._start_group_analysis(trigger, 1, automatic=True)

    async def _maybe_cleanup_group_analysis(self) -> None:
        """定期清理日报原始流水，控制 SQLite 体积。"""
        config = getattr(self, "_group_analysis_config", {}) or {}
        if not config.get("enabled", True):
            return
        now_ts = time.time()
        if self._last_group_analysis_cleanup and now_ts - self._last_group_analysis_cleanup < 6 * 3600:
            return
        self._last_group_analysis_cleanup = now_ts
        try:
            cutoff = datetime.now() - timedelta(days=config.get("retention_days", 30))
            deleted = await self.memory_storage.delete_group_analysis_before(cutoff)
            if deleted:
                logger.info("[群日报] 清理过期分析数据 %d 条", deleted)
        except Exception as exc:
            logger.debug("[群日报] 清理过期数据失败：%s", exc)

    def _store_long_term_memory(self, message: Message, session_id: str) -> None:
        """把有记忆价值的消息写入 SQLite 情景记忆（异步后台执行）

        打分规则：
        - 提到 bot → +0.2
        - 消息 > 20 字（分享/吐槽）→ +0.2
        - 含个人信息关键词（我叫/我喜欢/我的生日…）→ +0.3
        - 超过阈值 0.5 才值得长期记住
        - 带引用但不满足画像条件的短句以低重要性保存，仅作对话上下文
        """
        if not getattr(self, "long_term_memory_enabled", True):
            return
        # 卡片/转发是外部引用材料，不把其内容误记成发送者自己的事实。
        # 如果外层另有文字，只记外层文字和附件类型。
        if message.rich_only:
            return
        content = (message.outer_text or message.content).strip()
        if message.rich_type:
            content = f"{content} [{message.rich_type}]".strip()
        has_reply = bool(message.reply_to_id or message.reply_to_qq)
        has_explicit_target = bool(message.mentioned_user_ids) or has_reply
        # 明确回复的“我也是”“对”等极短接话也要留下，方便画像提炼时读取前后文；
        # 它们会被标记为仅上下文，不会进入画像事实或普通记忆召回。
        if not content or (len(content) < 4 and not has_explicit_target):
            return
        # 转发的领取口令/推广模板不是这个人说的话，不进长期记忆
        if self._is_promo_text(content):
            return

        self_statement = self._is_self_statement(content)
        # 普通短闲聊不进长期库，避免“说过一句就记住”；明确对 bot 说、
        # 自我描述和较完整的分享/吐槽仍然保留。带引用的短句另存为“仅上下文”，
        # 供画像理解前后文，但不会作为这个人的画像证据。
        context_only = has_explicit_target and not (
            message.mentioned_me or self_statement or len(content) > 20
        )
        # 纯 @ 在平台解析后通常只剩这个占位符；它虽没有实义文本，但仍是
        # 目标延续所需的关系证据。
        relationship_only = context_only or (
            has_explicit_target and content == "[无法识别的消息]"
        )
        if not (
            message.mentioned_me
            or self_statement
            or len(content) > 20
            or relationship_only
        ):
            return

        importance = 0.25 if context_only else 0.3
        if message.mentioned_me:
            importance += 0.2
        if len(content) > 20:
            importance += 0.2
        if any(kw in content for kw in self._PERSONAL_KEYWORDS):
            importance += 0.3 if self_statement else 0.1

        # 纯 @/短回复没有稳定语义，不参与画像和普通召回；但重启后目标判断仍
        # 需要知道它明确指向过谁，所以单独标记为“仅关系上下文”。
        if not context_only and not relationship_only and importance < 0.5:
            return

        bot_config = getattr(self, "config", {}) or {}
        memory = Memory(
            content=f"{message.sender_name}：{content[:200]}",
            memory_type="episodic",
            importance=min(1.0, importance),
            source_session=session_id,
            metadata={
                "sender_id": message.sender_id,
                "sender_name": message.sender_name,
                "mentioned_me": message.mentioned_me,
                "message_id": message.message_id,  # 检索时排除当前消息自召回
                "reply_to_id": message.reply_to_id,
                "reply_to_qq": message.reply_to_qq,
                # 引用的原文单独存：正文只放说话人自己说的话。
                # 拼接会让人以为「被引用的内容」是这个人说的——尤其是
                # 引用机器人自己时，等于把机器人的话记成群友的话。
                "quoted_content": (message.quoted_content or "")[:200],
                "mentioned_user_ids": message.mentioned_user_ids,
                "directed_to_bot": message.mentioned_me
                or (
                    str(message.reply_to_qq or "")
                    == str(bot_config.get("qq", {}).get("self_id", ""))
                    and bool(message.reply_to_qq)
                ),
                "profile_context_only": context_only or relationship_only,
                # 有实义内容（非纯应声）：重启恢复会话窗口时只取这类消息，
                # 避免“嗯”“好”“对”把真人对话挤出窗口。
                "meaningful": relationship_only
                or (
                    not context_only
                    and (message.mentioned_me or self_statement or len(content) > 20)
                ),
                "relationship_only": relationship_only,
            },
        )

        async def _save():
            try:
                # 写入去重：同会话同发送者已有近似内容 → 强化旧记忆，不新增重复条目
                # 关系消息即使正文都是“无法识别”，@对象也可能不同，不能按正文去重。
                dup = None
                if not relationship_only:
                    dup = await self.memory_storage.find_similar(
                        session_id, message.sender_id, content
                    )
                if dup is not None:
                    boost = max(0.05, memory.importance - dup.importance)
                    await self.memory_storage.bump_memories([dup.id], importance_boost=boost)
                    logger.debug(
                        "记忆去重：更新已有 #%d（重要性 %.2f→+%.2f），而非新增",
                        dup.id, dup.importance, boost,
                    )
                    return
                await self.memory_storage.store(memory)
                logger.debug(f"长期记忆已保存：重要性={memory.importance:.2f}")
            except Exception as e:
                logger.error(f"保存长期记忆失败：{e}")

        # 不阻塞消息处理主流程
        self._track_memory_task(_save())

    def _store_bot_memory(
        self,
        session_id: str,
        content: str,
        *,
        message_id: str = "",
        reply_to_id: str | None = None,
        reply_to_qq: str | None = None,
        quoted: bool = False,
        quote_reason: str = "",
    ) -> None:
        """把 bot 自己发出的消息写入 SQLite 情景记忆（异步后台执行）。

        用户消息走 _store_long_term_memory（按重要性筛选）；bot 的极短应声/表情
        不进长期库，避免 bot 自己的闲聊把会话记忆刷满；有实际内容的回复仍会
        保存，保证重启后可以恢复有意义的对话片段。
        """
        if not getattr(self, "long_term_memory_enabled", True):
            return
        content = content.strip()
        if not content or (
            len(content) < 8
            and not any(mark in content for mark in ("?", "？", "!", "！"))
        ):
            return
        self_id = str(self.config.get("qq", {}).get("self_id", ""))
        memory = Memory(
            content=f"{self.personality.name}：{content[:200]}",
            memory_type="episodic",
            importance=0.45,
            source_session=session_id,
            metadata={
                "sender_id": self_id,
                "sender_name": self.personality.name,
                "is_bot": True,
                "message_id": str(message_id or ""),
                "reply_to_id": reply_to_id,
                "reply_to_qq": reply_to_qq,
                # 真实是否发了引用消息。reply_to_id 有兜底（没引用时记的是
                # effective_message），拿它统计引用率会得到恒等于 100% 的
                # 假数字，所以这里单独记一份。
                "quoted": bool(quoted),
                "quote_reason": str(quote_reason or ""),
                # 有实义内容才能参与重启后的会话窗口恢复
                "meaningful": len(content) >= 8
                or any(mark in content for mark in ("?", "？", "!", "！")),
            },
        )

        async def _save():
            try:
                if self_id:
                    dup = await self.memory_storage.find_similar(
                        session_id, self_id, content
                    )
                    if dup is not None:
                        await self.memory_storage.bump_memories(
                            [dup.id], importance_boost=0.02
                        )
                        return
                await self.memory_storage.store(memory)
            except Exception as e:
                logger.error(f"保存机器人记忆失败：{e}")

        # 不阻塞消息处理主流程
        self._track_memory_task(_save())

    def _record_slang_occurrences_for_message(
        self, message: Message, session_id: str
    ) -> None:
        """Count glossary mentions from this incoming message, independent of reply generation."""
        if (
            not getattr(self, "long_term_memory_enabled", True)
            or not (getattr(self, "_slang_config", {}) or {}).get("enabled", True)
            or not getattr(message, "message_id", "")
            or not str(getattr(message, "content", "") or "").strip()
        ):
            return
        self._track_memory_task(
            self._record_slang_occurrence_task(
                str(message.content), session_id, str(message.message_id)
            )
        )

    async def _record_slang_occurrence_task(
        self, content: str, session_id: str, message_id: str
    ) -> None:
        try:
            matches = await self.memory_storage.match_slang(
                content, session=session_id, limit=0
            )
            if matches:
                await self.memory_storage.record_slang_occurrences(
                    [row["id"] for row in matches], session_id, message_id
                )
        except Exception as exc:
            logger.debug("记录黑话出现次数失败：%s", exc)

    def _track_memory_task(self, coroutine) -> asyncio.Task:
        """创建并跟踪轻量记忆后台任务。"""
        task = asyncio.create_task(coroutine)
        # 测试用 __new__ 造对象时实例上没有这个属性，惰性建一个。
        tasks = getattr(self, "_memory_tasks", None)
        if tasks is None:
            tasks = set()
            self._memory_tasks = tasks
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    def _maybe_schedule_digest(self, session_id: str) -> None:
        """检查是否该生成群聊纪要：距上次纪要的新消息达到固定条数就调度后台总结"""
        if (
            not getattr(self, "long_term_memory_enabled", True)
            or not self._digest_config.get("enabled", True)
        ):
            return
        if session_id in self._digest_tasks and not self._digest_tasks[session_id].done():
            return  # 已有纪要任务在跑，等它结束后重新计数

        since = self._last_digest_at.get(session_id, 0.0)
        window = self.context_manager.get_window(session_id)
        new_msgs = [m for m in window.messages if m.timestamp.timestamp() > since]
        if len(new_msgs) < self._digest_config.get("interval_messages", 20):
            return

        self._digest_tasks[session_id] = asyncio.create_task(
            self._generate_digest(session_id, new_msgs)
        )

    async def _generate_digest(self, session_id: str, messages: list) -> None:
        """把一批群聊消息压缩成纪要，存入长期记忆（后台执行，不阻塞消息流）"""
        try:
            if len(messages) < self._digest_config.get("min_messages", 10):
                return

            # 组织消息文本（带时间和发送者，供 LLM 总结）
            lines = []
            for m in messages:
                speaker = self.personality.name if m.is_bot else m.sender_name
                t = m.timestamp.strftime("%H:%M")
                lines.append(f"[{t}] {speaker}：{m.content[:80]}")
            chat_text = "\n".join(lines)

            provider = self._get_provider_for_role("digest")
            if not provider:
                return

            from modules.llm.base import ChatRequest
            req = ChatRequest(
                temperature=0.4,
                max_tokens=self._digest_config.get("max_tokens", 200),
                top_p=0.9,
            )
            req.add_system(
                "你是群聊纪要助手。把下面的群聊记录总结成2-4句简短的纪要："
                "①主要聊了什么话题；②谁提到的（用昵称）；③有没有值得记住的信息（约定、喜好、八卦）。"
                "口语化、像群友转述，不要寒暄、不要列点、不要复述原话。"
            )
            req.add_user(f"【群聊记录】\n{chat_text}")

            resp = await provider.chat(req)
            summary = (resp.content or "").strip()
            if not summary:
                return

            now = datetime.now()
            memory = Memory(
                content=f"【群聊纪要 {now.month}月{now.day}日 {now.strftime('%H:%M')}】{summary}",
                memory_type="session_summary",
                importance=0.75,
                source_session=session_id,
                tags=["纪要"],
                metadata={"kind": "session_summary"},
            )
            await self.memory_storage.store(memory)
            logger.info(f"[纪要] {session_id}：{summary[:60]}...")

            # 纪要覆盖到的最后一条消息时间；之后新到的消息下次再总结
            self._last_digest_at[session_id] = max(m.timestamp.timestamp() for m in messages)
        except Exception as e:
            logger.error(f"生成群聊纪要失败：{e}", exc_info=True)
        finally:
            self._digest_tasks.pop(session_id, None)

    def _is_personal_fact(self, memory) -> bool:
        """判断一条 episodic 记忆是否包含"关于发送者自己的事实"。

        判据只有句式（见 _is_self_statement）。曾经还有一条"高重要性且含第一
        人称即算自述"的兜底，但普通消息的 importance 可能因重复写入强化而升高，
        结果是「被保存/命中得多」的普通消息漂到高重要性后冒充自述。
        判不准的留给日常发言，信息不丢。
        """
        return self._is_self_statement(self._strip_speaker(memory.content or ""))

    # 「我是/我在」极易切错：「对我|是吧」「帮我|在群里」「我|是说」都会命中，
    # 但都不是在讲自己的身份或所在地。命中这类词时要看后面接的是不是名词性成分。
    _AMBIGUOUS_SELF_PREDICATES = ("是", "在")
    # 使役/受益动词后面的「我」是宾语（帮我…、让我…），不是在讲自己
    _OBJECT_MARKERS = ("帮", "让", "叫", "替", "陪", "请")
    # 否定/反讽式回应：形式像自述，意思正相反（「我喜欢个🥚」＝一点也不喜欢）
    _DISMISSIVE_MARKERS = (
        "个屁", "个鬼", "个头", "个球", "个毛", "个蛋", "个锤", "个🥚", "才怪",
    )
    # 名词性词性（含数词、时间词，覆盖「我是95年的」这类）
    _NOUNISH_POS = ("n", "j", "eng", "m", "t", "s", "f")
    # 没有 jieba 时用于识别“我是/我在”后面的动词、语气词。这里只拦
    # 明显的转折/宾语结构，保留“我在看电影”“我是学生”这类正常自述。
    _NON_NOUNISH_TAIL_PREFIXES = (
        "说", "想", "要", "帮", "让", "能", "会", "是不是",
        "看我", "看谁", "吗", "吧", "呢", "啊", "呀", "了",
    )

    @classmethod
    def _is_self_statement(cls, content: str) -> bool:
        """判断文本是否真的在描述发送者自己。

        群聊里的单条消息是孤立片段，很可能是在回别人的话，所以不能只做
        子串匹配——「就这么对我是吧」「我喜欢个🥚」形式上都能命中。
        判不准的不算自述，但仍会作为日常发言参与提炼，信息不会丢。
        """
        text = (content or "").strip()
        if not text or any(mark in text for mark in cls._DISMISSIVE_MARKERS):
            return False
        hits = [kw for kw in PERSONAL_KEYWORDS if kw in text]
        if not hits:
            return False
        # 非歧义关键词（我家/我住/我老婆…）命中即可
        if any(kw[1:] not in cls._AMBIGUOUS_SELF_PREDICATES for kw in hits):
            return True
        return any(cls._is_identity_statement(text, kw) for kw in hits)

    @classmethod
    def _is_identity_statement(cls, text: str, keyword: str) -> bool:
        """「我是X」「我在X」中的 X 是否是名词性成分（身份、所在地）。"""
        index = text.find(keyword)
        while index >= 0:
            preceded_by_object_marker = (
                index > 0 and text[index - 1] in cls._OBJECT_MARKERS
            )
            if not preceded_by_object_marker:
                tail = text[index + len(keyword):].strip()
                if tail and cls._tail_is_nounish(tail):
                    return True
            index = text.find(keyword, index + 1)
        return False

    @classmethod
    def _tail_is_nounish(cls, tail: str) -> bool:
        """判断「我是/我在」后面接的是不是名词性成分。"""
        # 「我是…的」是典型判断句（我是玩周瑜的），照样算身份陈述
        normalized = tail.strip()
        if normalized.rstrip("。！!？?～~ ").endswith("的"):
            return True
        if not normalized or normalized.startswith(cls._NON_NOUNISH_TAIL_PREFIXES):
            return False
        try:
            import jieba
            jieba.setLogLevel(logging.WARNING)
            import jieba.posseg as pseg
            for word, flag in pseg.cut(normalized):
                if not word.strip():
                    continue
                return flag.startswith(cls._NOUNISH_POS)
        except Exception:
            # 没有分词器时采用保守回退：至少需要两个有效字符，避免
            # “我是吧/我是说……”等语气或话头被记成个人事实。
            return len(normalized.strip("。！!？?～~ ")) >= 2
        return False

    def _is_meaningful_chat(self, memory) -> bool:
        """判断一条记忆是否是有信息量的日常发言（可参与画像推断）。

        - 太短 / 纯富媒体占位（图片、表情包、转发、链接摘要）没有稳定信号
        - 只留正常聊天内容，供画像从"常聊话题 / 说话风格 / 行为习惯"中推断
        """
        content = self._strip_speaker(memory.content or "")
        if (memory.metadata or {}).get("is_bot"):
            return False
        if len(content) < 8:
            return False
        if content.startswith("[") and content.endswith("]"):
            return False
        # 历史库里已存的口令广告：模板文本，不参与画像提炼
        if self._is_promo_text(content):
            return False
        return True

    @staticmethod
    def _strip_speaker(content: str) -> str:
        """剥掉记忆内容开头的「昵称：」前缀（昵称可能随改群名片变化）。"""
        if "：" in content:
            head, rest = content.split("：", 1)
            if len(head) <= 40 and not head.startswith(("http", "[", "【")):
                return rest.strip()
        return content.strip()

    @staticmethod
    def _dedupe_messages(msgs: list, cap: int) -> list:
        """按内容去重（近似），保留时间较新的，最多 cap 条。"""
        out: list = []
        seen: set = set()
        for m in msgs:  # 调用方已按时间倒序
            key = GroupChatBot._strip_speaker(m.content or "")[:30]
            if key in seen:
                continue
            seen.add(key)
            out.append(m)
            if len(out) >= cap:
                break
        return out

    # 这些消息即使字数不短，也常常只是接话、附和或指代前文；补上下文后再交给
    # 模型判断，避免把别人刚说的兴趣/经历套到目标用户身上。
    _PROFILE_CONTEXT_MARKERS = (
        "我也是", "我也", "俺也", "我呢", "同上", "一样", "你说的",
        "这个", "那个", "这样", "那样", "上面", "楼上", "刚才", "刚刚",
        "确实", "对啊", "是啊", "不是吧", "笑死", "他说", "她说",
        "他们", "她们", "别人", "对方", "那个人",
    )

    @classmethod
    def _needs_profile_context(cls, memory) -> bool:
        """判断一条目标发言是否可能脱离前后文就无法准确理解。"""
        content = cls._strip_speaker(memory.content or "")
        if not content:
            return False
        metadata = memory.metadata or {}
        if metadata.get("reply_to_id") or metadata.get("reply_to_qq"):
            return True
        if len(content) <= 24:
            return True
        return any(marker in content for marker in cls._PROFILE_CONTEXT_MARKERS)

    async def _render_profile_context(
        self,
        targets: list,
        before: int = 2,
        after: int = 2,
        max_targets: int = 12,
        since: Optional[datetime] = None,
    ) -> str:
        """渲染少量消歧上下文；上下文中的他人发言永远不作为画像证据。"""
        reader = getattr(self.memory_storage, "get_profile_context", None)
        if not callable(reader):
            return ""
        selected = sorted(
            [m for m in (targets or []) if getattr(m, "id", None)],
            key=lambda m: m.created_at,
            reverse=True,
        )[:max(1, int(max_targets))]
        blocks = []
        seen_ids = set()
        for target in selected:
            if target.id in seen_ids:
                continue
            seen_ids.add(target.id)
            try:
                rows = await reader(
                    target.id, before=before, after=after, since=since
                )
            except Exception as exc:
                logger.debug("[画像] 读取对话上下文失败（编号%s）：%s", target.id, exc)
                continue
            if len(rows) <= 1:
                continue
            lines = []
            has_target = False
            for row in rows:
                content = self._strip_speaker(row.content or "")[:120]
                if not content:
                    continue
                metadata = row.metadata or {}
                sender = (
                    metadata.get("sender_name")
                    or (
                        getattr(getattr(self, "personality", None), "name", "Bot")
                        if metadata.get("is_bot") else "群友"
                    )
                    or metadata.get("sender_id")
                    or "群友"
                )
                if row.id == target.id:
                    label = "目标发言"
                    has_target = True
                else:
                    label = "上下文"
                lines.append(f"[{label}] {sender}：{content}")
            if has_target and len(lines) > 1:
                blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    # 画像里不该出现的用词：prompt 已明令禁止推测，但模型偶尔还是会写。
    # 这里不直接丢弃（画像其余部分可能是对的），而是打标记交给 Web 端展示，
    # 方便人工核对原句后修正。
    _PROFILE_HEDGE_WORDS = (
        "可能", "似乎", "也许", "大概", "或许", "貌似", "估计", "应该是",
    )
    # 对任何人都成立、等于没说的描述
    _PROFILE_VAGUE_PATTERNS = (
        "关注游戏话题", "涉及游戏话题", "喜欢和群友互动", "与群友互动",
        "发言活跃", "群内活跃", "热衷于群聊", "关注度高",
    )
    _PROFILE_DOSSIER_MARKERS = ("该用户", "此人", "该群友")
    _PROFILE_FIRST_PERSON_MARKERS = ("我", "印象里")

    # 画像正文的最大长度：累加机制下画像会一轮轮变长，不设上限最终会膨胀成
    # 一段小作文，既挤占提示词也没人看得下去。
    _PROFILE_MAX_CHARS = 120
    # 模型偶尔会带上元话语开头（"更新后画像：""综合来看："），那不是画像内容
    _PROFILE_META_PREFIXES = (
        "更新后画像：", "更新后的画像：", "更新画像：", "画像：", "更新：",
        "更新后印象：", "我对这个人的印象：", "我的印象：", "印象：",
        "综合来看：", "综合以上：", "总结：", "以下是画像：", "新画像：",
    )

    @classmethod
    def _normalize_profile_summary(cls, summary: str) -> str:
        """清理画像正文：剥掉元话语前缀，并按句子边界收进长度上限。"""
        text = (summary or "").strip().strip('"\'“”')
        changed = True
        while changed:
            changed = False
            for prefix in cls._PROFILE_META_PREFIXES:
                if text.startswith(prefix):
                    text = text[len(prefix):].strip()
                    changed = True
        if len(text) <= cls._PROFILE_MAX_CHARS:
            return text

        # 超长：按句子边界保留完整句，避免从半句切断
        import re as _re
        sentences = _re.split(r"(?<=[。；;！!？?])", text)
        kept = ""
        for sentence in sentences:
            if kept and len(kept) + len(sentence) > cls._PROFILE_MAX_CHARS:
                break
            kept += sentence
        kept = kept.strip()
        if kept:
            return kept[:cls._PROFILE_MAX_CHARS].rstrip("，,、;； ")
        return text[:cls._PROFILE_MAX_CHARS].rstrip("，,、;； ")

    # === MBTI 性格倾向分析（与画像共用素材） ===
    # 说明：MBTI 本身不是严谨心理测量，这里只作为"从群聊行为看性格倾向"的
    # 娱乐向分析展示，不参与回复生成，避免 bot 在群里给人贴标签。
    _MBTI_AXES = (
        ("E", "I", "E/I"),
        ("S", "N", "S/N"),
        ("T", "F", "T/F"),
        ("J", "P", "J/P"),
    )
    # 素材太少时四个维度基本靠猜，不如不给
    _MBTI_MIN_SAMPLES = 8

    @staticmethod
    def _parse_confidence(raw: str) -> float:
        """宽松解析置信度：兼容 0.65 / 65% / 「0.6（中）」等写法，解析不出按 0 处理。"""
        import re as _re

        text = (raw or "").strip()
        match = _re.search(r"\d+(?:\.\d+)?", text)
        if not match:
            return 0.0
        try:
            value = float(match.group(0))
        except ValueError:
            return 0.0
        if "%" in text or value > 1.0:
            value = value / 100 if value > 1.0 else value
        return max(0.0, min(1.0, value))

    @classmethod
    def _parse_mbti_response(cls, content: str) -> Optional[dict]:
        """解析 MBTI 四行输出；任一维度缺失就返回 None（宁可不显示也不猜）。

        期望格式（每行）：`E/I: I | 0.65 | 很少主动开话题，多是被点名才回`
        置信度一栏容错：模型偶尔写成百分比或带注释，解析不出按 0 处理。
        """
        import re as _re

        text = _re.sub(r"<think>.*?</think>", "", content or "", flags=_re.DOTALL)
        dimensions = []
        letters = []
        for first, second, label in cls._MBTI_AXES:
            pattern = (
                rf"{first}\s*/\s*{second}\s*[:：]\s*([{first}{second}])"
                rf"\s*[|｜]\s*([^|｜\n]*)[|｜]\s*(.+)"
            )
            match = _re.search(pattern, text, _re.IGNORECASE)
            if not match:
                return None
            letter = match.group(1).upper()
            dimensions.append({
                "axis": label,
                "letter": letter,
                "confidence": round(cls._parse_confidence(match.group(2)), 2),
                "reason": match.group(3).strip().strip("。").strip()[:60],
            })
            letters.append(letter)
        return {"type": "".join(letters), "dimensions": dimensions}

    async def _analyze_mbti(
        self,
        provider,
        name: str,
        profile_summary: str,
        self_text: str,
        daily_text: str,
    ) -> Optional[dict]:
        """根据群聊行为判断 MBTI 四维倾向。失败返回 None，不影响画像本身。"""
        from modules.llm.base import ChatRequest

        req = ChatRequest(temperature=0.2, max_tokens=400, top_p=0.9)
        req.add_system(
            "你是性格倾向分析助手。根据群友在群聊里的实际行为判断 MBTI 四个维度。\n"
            "维度按群聊行为理解，不是做量表题：\n"
            "E/I 外向-内向：主动开话题、拉人互动、发言频繁 vs 多为被动回应、话少\n"
            "S/N 实感-直觉：聊具体的事、细节、操作和数值 vs 聊想法、联想、类比、玩抽象梗\n"
            "T/F 思考-情感：就事论事、讲道理、直接指出问题 vs 照顾对方感受、情绪表达多\n"
            "J/P 判断-知觉：有计划、守时守规律、说到做到 vs 随性、临时起意、作息不定\n"
            "\n校准（很重要）：\n"
            "- 群聊场景天然显得随意，不要因为「在群里闲聊」就一律判 P。"
            "有固定作息、按计划推进的事、长期坚持的习惯、守时守约，这些都是 J 的证据。\n"
            "- 资料里只有TA说过的话，不要因为「有发言」就默认判 E。"
            "要看是否主动发起话题、拉人互动；多为被动接话、被点名才出现的是 I。\n"
            "- 四个维度要分别独立判断，不要为了凑成常见类型而互相迁就。\n"
            "\n严格输出四行，每行格式为「维度: 字母 | 置信度 | 依据」，不要输出其他内容：\n"
            "E/I: X | 0.65 | 依据\n"
            "S/N: X | 0.6 | 依据\n"
            "T/F: X | 0.55 | 依据\n"
            "J/P: X | 0.7 | 依据\n"
            "\n置信度是 0 到 1 的小数。依据必须是资料里出现过的具体行为，20字以内，"
            "不要复述原话。某个维度资料不足以判断时，仍要给字母，但置信度填 0.3 以下。"
        )
        parts = [f"群友「{name}」的资料："]
        if profile_summary:
            parts.append(f"【已有画像】\n{profile_summary}")
        if self_text:
            parts.append(f"【自我描述】\n{self_text}")
        if daily_text:
            parts.append(f"【日常发言】\n{daily_text}")
        req.add_user("\n".join(parts))

        try:
            resp = await provider.chat(req)
        except Exception as exc:
            logger.warning("[MBTI] %s 分析失败：%s", name, exc)
            return None
        parsed = self._parse_mbti_response(resp.content if resp else "")
        if not parsed:
            logger.info("[MBTI] %s 输出无法解析，跳过", name)
            return None
        parsed["analyzed_at"] = datetime.now().isoformat()
        logger.info(
            "[MBTI] %s：类型=%s（%s）",
            name, parsed["type"],
            "、".join(f"{d['axis']}{d['letter']}{d['confidence']}" for d in parsed["dimensions"]),
        )
        return parsed

    @staticmethod
    def _strip_profile_prefix(content: str) -> str:
        """取画像正文（去掉「【用户画像 名字】」前缀），用于喂回给模型做增量修订。"""
        text = (content or "").strip()
        if text.startswith("【用户画像") and "】" in text:
            text = text.split("】", 1)[1]
        return text.strip()

    @classmethod
    def _profile_distill_system_prompt(cls, bot_name: str = "爱丽丝") -> str:
        """爱丽丝第一人称印象，不是旁观者档案。"""
        name = (bot_name or "爱丽丝").strip() or "爱丽丝"
        return (
            f"你在帮{name}整理她对群友的印象。用{name}的第一人称来写，"
            "像她自己记得这个人，而不是旁观者在做人物档案。\n"
            "根据【自我描述】和【日常发言】，写出她对这个人长期稳定的印象"
            "（职业、常玩的游戏、作息、习惯、性格、常聊话题，以及相处时反复出现的感觉）。\n"
            "- 【自我描述】是对方直接说过的关于自己的话，较可信\n"
            "- 【日常发言】是对方的日常聊天，只从反复出现的模式里归纳\n"
            "- 两类素材都是从群聊里摘出来的孤立单句，很多是在回别人的话，"
            "看不到上下文。读不懂或像是在接别人话茬的，直接跳过，不要硬解释。\n"
            "- 【对话上下文】只用于理解【目标发言】的指代和语气；上下文里的其他人"
            "说过的兴趣、经历、身份和观点，绝对不能归到这个人身上。\n"
            "- 【已有印象】是她之前根据更早聊天留下的记忆（本次资料里可能不再提到）\n"
            "\n给了【已有印象】时，要在它的基础上更新，而不是重写：\n"
            "A. 保留仍然成立的稳定印象（职业、所在地、长期爱好），"
            "即使这次资料里没再提到也要留着——人不会因为最近没说就不是那样的人。\n"
            "B. 新资料和已有印象冲突时以新资料为准，直接改掉旧结论。\n"
            "C. 新资料里发现的新的稳定特征，补充进去。\n"
            "D. 已有印象里明显是一次性事件、或事后看判断错的，删掉。\n"
            "E. 如果已有印象是第三人称档案口吻（该用户/此人/TA常…），"
            "改写成第一人称，事实保留。\n"
            "\n判断标准：\n"
            "1. 只写反复出现、多次印证的事。一次性事件（某天加班、家里进水、某次消费）"
            "是经历不是特征，不要写。\n"
            "2. 群聊里大量是玩笑、玩梗、反讽，不要当真；被认真提过或多次提到的才算。\n"
            "3. 不确定的就不写，不要用「可能」「似乎」「也许」「大概」这类词。\n"
            "4. 不要写对谁都成立的空话，例如「关注游戏话题」「喜欢和群友互动」"
            "「发言活跃」。只写能把这个人和别人区分开的信息。\n"
            "5. 不要猜年龄、收入、家境；性别没明说就用对方名字，不要写「他/她」「TA」。\n"
            "6. 用第一人称：以「我」来写，可以说「我记得」「印象里」「我觉得」。"
            "点名用对方名字。不要用「该用户」「此人」「TA」。"
            "不复述原话，不解释推理过程。\n"
            "7. 相处感觉只能写聊天里反复出现的，没有依据就不要写好感或讨厌。\n"
            "8. 只能写这份资料或已有印象里出现过的内容。没出现过的职业、地名、游戏名，"
            "一个字都不能出现——绝对不要把别人的情况套到这个人身上。\n"
            "\n粒度要求：写具体的东西——做什么工作或在哪读书、常玩什么、什么作息或"
            "习惯、说话有什么特点，每一项都必须有出处；"
            "不要写「是个游戏爱好者」「喜欢和大家聊天」这种笼统评价。\n"
            "\n输出一段完整的第一人称印象（不是修改说明、不要分点、不要加"
            "「更新后画像：」「我的印象：」这类开头），必须控制在120字以内——"
            "这是硬性要求，累积的内容变多时要做取舍，只保留最能代表这个人的信息。\n"
            "只要能找到一条具体且反复出现的信息，就要写出来。"
            "只有当资料和已有印象里都找不到任何具体信息时，才输出「无法提炼」四个字。"
        )

    @classmethod
    def _profile_quality_warnings(cls, summary: str) -> list:
        """标出画像里的可疑表述（推测、档案口吻、空话），供人工复核。"""
        text = summary or ""
        warnings = []
        hedges = [w for w in cls._PROFILE_HEDGE_WORDS if w in text]
        if hedges:
            warnings.append("含推测用词：" + "、".join(hedges))
        if "他/她" in text or "TA" in text:
            warnings.append("性别不明确")
        dossier = [m for m in cls._PROFILE_DOSSIER_MARKERS if m in text]
        if dossier:
            warnings.append("档案口吻：" + "、".join(dossier))
        if text and not any(m in text for m in cls._PROFILE_FIRST_PERSON_MARKERS):
            warnings.append("不是第一人称")
        vague = [p for p in cls._PROFILE_VAGUE_PATTERNS if p in text]
        if vague:
            warnings.append("描述空泛：" + "、".join(vague))
        return warnings

    @staticmethod
    def _is_profile_refusal(summary: str) -> bool:
        """判断画像提炼输出是否是 LLM 的拒绝文本（素材太散时会答"无法提炼"）。

        拒绝文本存成画像会污染检索：召回时 bot 会"记得"一段关于某人的废话。
        拒绝语可能藏在句中（如"……从现有发言中难以提炼出明确特征"），所以扫全文；
        这些短语不会出现在真正的画像里，全文匹配不会误伤。
        """
        markers = (
            "无法提炼", "无法判断", "无法从", "信息不足", "不足以",
            "难以提炼", "难以判断", "没有足够", "缺乏可识别", "无明确语义",
            "提炼不出", "无稳定",
        )
        text = summary or ""
        return any(m in text for m in markers)

    async def _distill_user_profiles(self, force: bool = False) -> dict:
        """从情景记忆提炼用户画像（semantic 记忆，后台执行）。

        每个发送者的画像由两部分信号合成，写成爱丽丝的第一人称印象：
        - 【自我描述】对方直接说过的关于自己的话（较可信）
        - 【日常发言】对方的日常聊天，从中推断兴趣/性格/习惯等稳定倾向
        已有画像且没有"新自述 + 足够新日常发言"时跳过；force=True 强制重炼。
        画像存为 semantic 记忆，语义检索时可被召回。
        """
        result = {"distilled": 0, "skipped": 0, "failed": 0, "error": ""}
        if (
            not getattr(self, "long_term_memory_enabled", True)
            or not self._profile_config.get("enabled", True)
        ):
            return result
        guard = getattr(self, "_profile_distill_guard", None)
        if guard is None:
            guard = threading.Lock()
            self._profile_distill_guard = guard
        if not guard.acquire(blocking=False):
            result["error"] = "profile distillation already running"
            result["skipped"] += 1
            return result
        min_facts = self._profile_config.get("min_facts", 2)
        daily_min = self._profile_config.get("daily_min_messages", 8)
        window_days = self._profile_config.get("daily_window_days", 15)
        refresh_daily = self._profile_config.get("refresh_daily_count", 5)
        mbti_refresh_daily = self._profile_config.get("mbti_refresh_daily_count", 12)
        mbti_enabled = self._profile_config.get("mbti_enabled", True)
        context_enabled = self._profile_config.get("context_enabled", True)
        context_neighbors = self._profile_config.get("context_neighbors", 2)
        context_max_targets = self._profile_config.get("context_max_targets", 12)
        try:
            profiles = await self.memory_storage.get_profiles()
            profile_by_scope = {}
            for p in profiles:
                sender_id = (p.metadata or {}).get("sender_id")
                if not sender_id:
                    continue
                scope = p.source_session or (p.metadata or {}).get("profile_session", "")
                key = (str(sender_id), "" if self.memory_share_across_sessions else scope)
                # get_profiles 按最近访问/更新倒序；旧库若存在重复画像，保留最新的一条。
                if key not in profile_by_scope:
                    profile_by_scope[key] = p

            # 先列出有素材的用户/会话，再分别取每个范围自己的最近 2000 条。
            # 不能用全局最近 2000 条，否则活跃群会把冷门用户挤出画像素材。
            scopes = await self.memory_storage.get_profile_scopes(
                share_across_sessions=self.memory_share_across_sessions,
            )
            suppressions = await self.memory_storage.get_profile_suppressions()
            profile_attempts = await self.memory_storage.get_profile_attempts()

            async def remember_profile_attempt(scope_key, material_sig) -> None:
                """持久化无结果/失败的素材签名，避免重启后重复问同一批素材。"""
                self._profile_failed_material[scope_key] = material_sig
                try:
                    await self.memory_storage.set_profile_attempt(
                        scope_key[0],
                        scope_key[1],
                        material_sig[0],
                        material_sig[1],
                    )
                except Exception as exc:
                    # 记录失败不能反过来阻断其它用户画像；内存标记仍然有效。
                    logger.debug("[画像] 保存提炼尝试记录失败：%s", exc)

            by_scope: dict[tuple, dict] = {}
            for sid, source_scope in scopes:
                scope_key = (
                    str(sid),
                    "" if self.memory_share_across_sessions else source_scope,
                )
                try:
                    materials = await self.memory_storage.get_profile_materials(
                        sid,
                        source_session=source_scope,
                        share_across_sessions=self.memory_share_across_sessions,
                        limit=2000,
                        after=suppressions.get(scope_key),
                    )
                except Exception as exc:
                    logger.warning("[画像] %s 素材读取失败，跳过本范围：%s", sid, exc)
                    result["failed"] += 1
                    if not result["error"]:
                        result["error"] = str(exc)
                    continue
                if not materials:
                    continue
                entry = by_scope.setdefault(
                    scope_key, {"self": [], "daily": [], "latest_name": ""}
                )
                for m in materials:
                    meta = m.metadata or {}
                    if meta.get("is_bot") or meta.get("profile_context_only"):
                        continue
                    if meta.get("sender_name"):
                        entry["latest_name"] = meta["sender_name"]
                    if self._is_personal_fact(m):
                        entry["self"].append(m)
                    elif self._is_meaningful_chat(m):
                        entry["daily"].append(m)

            provider = self._get_provider_for_role("profile")
            if not provider:
                result["error"] = "no active provider"
                return result

            mbti_provider = self._get_provider_for_role("mbti", fallback=provider)

            from modules.llm.base import ChatRequest
            from datetime import timedelta

            now = datetime.now()
            cutoff = now - timedelta(days=window_days)

            for scope_key, entry in by_scope.items():
                sid, profile_scope = scope_key
                self_facts = sorted(entry["self"], key=lambda m: m.created_at, reverse=True)
                daily = sorted(entry["daily"], key=lambda m: m.created_at, reverse=True)
                existing = profile_by_scope.get(scope_key)
                latest_name = entry["latest_name"] or "该用户"

                # 素材不足：自述少且日常发言也少 → 无可提炼
                if len(self_facts) < min_facts and len(daily) < daily_min:
                    logger.debug(
                        "[画像] 跳过 %s：素材不足（自述%d < %d 且日常%d < %d）",
                        latest_name, len(self_facts), min_facts, len(daily), daily_min,
                    )
                    result["skipped"] += 1
                    continue

                # 提炼不出稳定特征的人：素材没变化就别每轮都再问一次 LLM。
                # （已有画像的人由下面的"新素材"门槛把关，这条覆盖的是还没有画像的人）
                material_sig = (len(self_facts), len(daily))
                failed_sig = self._profile_failed_material.get(scope_key)
                if failed_sig is None:
                    failed_sig = profile_attempts.get(scope_key)
                if not force and failed_sig == material_sig:
                    logger.debug(
                        "[画像] 跳过 %s：上次提炼不出且素材无变化（自述%d 日常%d）",
                        latest_name, len(self_facts), len(daily),
                    )
                    result["skipped"] += 1
                    continue

                # 已有画像且没有足够新素材 → 跳过（避免每次发言都刷）
                if not force and existing and existing.created_at:
                    newest_self = self_facts[0].created_at if self_facts else None
                    has_new_self = newest_self is not None and newest_self > existing.created_at
                    new_daily = [m for m in daily if m.created_at > existing.created_at]
                    if not has_new_self and len(new_daily) < refresh_daily:
                        result["skipped"] += 1
                        continue

                # 构建样本：自述最多 12 条，日常发言限最近窗口内最多 20 条
                unique_facts = self._dedupe_messages(self_facts, 12)
                daily_window = [m for m in daily if m.created_at > cutoff]
                unique_daily = self._dedupe_messages(daily_window, 20)

                def render_section(msgs: list, cap_len: int = 120) -> str:
                    return "\n".join(
                        self._strip_speaker(m.content or "")[:cap_len] for m in reversed(msgs)
                    )

                def source_lines(msgs: list, cap_len: int = 120) -> list:
                    """留存提炼素材原句，供 Web 端追溯"哪句话导致了这个结论"。"""
                    return [
                        self._strip_speaker(m.content or "")[:cap_len]
                        for m in reversed(msgs)
                        if (m.content or "").strip()
                    ]

                self_text = render_section(unique_facts)
                daily_text = render_section(unique_daily)
                context_text = ""
                if context_enabled:
                    context_targets = [
                        item for item in unique_facts + unique_daily
                        if self._needs_profile_context(item)
                    ]
                    context_text = await self._render_profile_context(
                        context_targets,
                        before=context_neighbors,
                        after=context_neighbors,
                        max_targets=context_max_targets,
                        since=suppressions.get(scope_key),
                    )
                existing_meta = (existing.metadata or {}) if existing else {}
                # 带质量警告的旧画像仅供面板复核，不能当作可信结论回灌给 LLM，
                # 否则一次错误推测会在后续增量更新中反复自我强化。
                previous_summary = "" if existing_meta.get("warnings") else self._strip_profile_prefix(
                    existing.content if existing else ""
                )

                # 累加而非重写：素材窗口只有最近15天，若每次从零重写，
                # 职业、所在地这类稳定事实会随旧消息滚出窗口而被"忘掉"。
                # 把已有画像一并给模型，让它在旧结论上修订。
                req = ChatRequest(temperature=0.3, max_tokens=300, top_p=0.9)
                bot_name = getattr(getattr(self, "personality", None), "name", "") or "爱丽丝"
                req.add_system(self._profile_distill_system_prompt(bot_name))
                parts = [f"群友「{latest_name}」的资料："]
                if previous_summary:
                    parts.append(f"【已有印象】\n{previous_summary}")
                if self_text:
                    parts.append(f"【自我描述】\n{self_text}")
                if daily_text:
                    parts.append(f"【日常发言】\n{daily_text}")
                if context_text:
                    parts.append(
                        "【对话上下文（仅用于消歧，非画像证据）】\n" + context_text
                    )
                req.add_user("\n".join(parts))
                try:
                    resp = await provider.chat(req)
                except Exception as exc:
                    logger.warning("[画像] %s 提炼失败，继续处理其他用户：%s", latest_name, exc)
                    result["failed"] += 1
                    await remember_profile_attempt(scope_key, material_sig)
                    if not result["error"]:
                        result["error"] = str(exc)
                    continue
                summary = (getattr(resp, "content", "") or "").strip().strip('"\'“”')
                if not summary:
                    logger.info("[画像] 跳过 %s：语言模型返回空", latest_name)
                    await remember_profile_attempt(scope_key, material_sig)
                    result["skipped"] += 1
                    continue
                if self._is_profile_refusal(summary):
                    logger.info("[画像] 跳过 %s：素材判断不出稳定特征（%s）",
                                latest_name, summary[:40])
                    await remember_profile_attempt(scope_key, material_sig)
                    result["skipped"] += 1
                    continue
                summary = self._normalize_profile_summary(summary)
                if not summary:
                    logger.info("[画像] 跳过 %s：清理后无有效内容", latest_name)
                    await remember_profile_attempt(scope_key, material_sig)
                    result["skipped"] += 1
                    continue
                self._profile_failed_material.pop(scope_key, None)

                # 样本里最新一条的来源会话作为画像归属会话
                sample = unique_facts + unique_daily
                src_session = (
                    profile_scope
                    if not self.memory_share_across_sessions
                    else (sample[0].source_session if sample else "")
                )
                warnings = self._profile_quality_warnings(summary)
                if warnings:
                    logger.info("[画像] %s 质量提示：%s", latest_name, "；".join(warnings))
                # MBTI：与画像共用素材，只在画像确实更新且素材足够时才分析。
                # 失败或素材不足时沿用上一次的结果，不影响画像写入。
                mbti = existing_meta.get("mbti")
                sample_size = len(unique_facts) + len(unique_daily)
                new_material_count = (
                    sample_size
                    if not existing
                    else sum(
                        1 for item in unique_facts + unique_daily
                        if item.created_at > existing.created_at
                    )
                )
                refresh_mbti = (
                    not mbti
                    or force
                    or new_material_count >= mbti_refresh_daily
                )
                if mbti_enabled and sample_size >= self._MBTI_MIN_SAMPLES and refresh_mbti:
                    fresh = await self._analyze_mbti(
                        mbti_provider, latest_name, summary, self_text, daily_text
                    )
                    if fresh:
                        fresh["sample_size"] = sample_size
                        mbti = fresh

                # 面板删除画像与本轮提炼可能并发；删除端会持有同一把锁，
                # 这里再读一次抑制点，兼容其它直接调用 storage.delete 的路径。
                try:
                    latest_suppressions = await self.memory_storage.get_profile_suppressions()
                except Exception as exc:
                    logger.warning("[画像] %s 保存前无法确认删除抑制，跳过本轮：%s", latest_name, exc)
                    result["failed"] += 1
                    if not result["error"]:
                        result["error"] = str(exc)
                    continue
                if latest_suppressions.get(scope_key):
                    logger.info("[画像] %s 已在提炼期间被删除，跳过本轮写回", latest_name)
                    result["skipped"] += 1
                    continue

                new_profile = Memory(
                    content=f"【用户画像 {latest_name}】{summary}",
                    memory_type="semantic",
                    importance=0.8,
                    source_session=src_session,
                    tags=["用户画像"],
                    created_at=now,
                    last_accessed=now,
                    metadata={
                        "profile": True,
                        "sender_id": sid,
                        "sender_name": latest_name,
                        "profile_session": src_session,
                        "fact_count": len(unique_facts),
                        "daily_count": len(unique_daily),
                        # 留存提炼素材：Web 端据此追溯"哪句话导致了这个结论"
                        "source_facts": source_lines(unique_facts),
                        "source_daily": source_lines(unique_daily),
                        "warnings": warnings,
                        # 累积轨迹：画像是在历次结论上迭代出来的，不是本次素材的快照
                        "first_distilled_at": (
                            existing_meta.get("first_distilled_at") or now.isoformat()
                        ),
                        "last_distilled_at": now.isoformat(),
                        "distill_count": int(existing_meta.get("distill_count", 0) or 0) + 1,
                        "previous_summary": previous_summary,
                        "mbti": mbti,
                    },
                )
                try:
                    if existing and existing.id:
                        new_profile.id = existing.id
                        await self.memory_storage.update_memory(new_profile)
                    else:
                        await self.memory_storage.store(new_profile)
                    await self.memory_storage.clear_profile_suppression(sid, profile_scope)
                    await self.memory_storage.clear_profile_attempt(sid, profile_scope)
                except Exception as exc:
                    logger.warning("[画像] %s 保存失败，继续处理其他用户：%s", latest_name, exc)
                    result["failed"] += 1
                    if not result["error"]:
                        result["error"] = str(exc)
                    continue
                result["distilled"] += 1
                logger.info(f"[画像] {latest_name}：{summary[:50]}...")
        except Exception as e:
            logger.error(f"提炼用户画像失败：{e}", exc_info=True)
            result["error"] = str(e)
        finally:
            guard.release()
        return result

    async def _maybe_distill_profiles(self) -> None:
        """定时触发画像提炼（按 interval_minutes 节流，避免频繁调用 LLM）"""
        if (
            not getattr(self, "long_term_memory_enabled", True)
            or not self._profile_config.get("enabled", True)
        ):
            return
        import time
        interval = max(5, self._profile_config.get("interval_minutes", 30))
        now = time.time()
        if self._last_profile_distill and (now - self._last_profile_distill) < interval * 60:
            return
        self._last_profile_distill = now
        await self._distill_user_profiles(force=False)

    # === 群聊黑话提取 ===

    # 提取结果的过滤：这些是通用网络用语，不是这个群特有的，收进词表没意义
    _SLANG_TOO_COMMON = {
        "yyds", "绝了", "笑死", "牛逼", "破防", "emo", "666", "awsl",
        "无语", "离谱", "摆烂", "内卷", "润", "上头", "真香", "社死",
    }

    @classmethod
    def _parse_slang_lines(cls, content: str) -> list[dict]:
        """解析黑话提取结果：每行 `词 | 含义 | 例句`（例句可省略）。"""
        import re as _re

        text = _re.sub(r"<think>.*?</think>", "", content or "", flags=_re.DOTALL)
        items = []
        seen = set()
        for line in text.splitlines():
            line = line.strip().lstrip("-•*0123456789. ").strip()
            if not line or "|" not in line and "｜" not in line:
                continue
            parts = [p.strip() for p in _re.split(r"[|｜]", line)]
            if len(parts) < 2:
                continue
            term, meaning = parts[0].strip("「」\"'`【】 "), parts[1]
            example = parts[2] if len(parts) > 2 else ""
            if not term or not meaning or len(term) > 20 or len(meaning) < 2:
                continue
            if term.lower() in cls._SLANG_TOO_COMMON:
                continue
            # 「词」这一栏偶尔会被写成说明句，明显过长的丢掉
            if len(term) > 12 and len(term) > len(meaning):
                continue
            key = term.lower()
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "term": term,
                "meaning": meaning[:120],
                "example": example[:80],
            })
        return items

    @classmethod
    def _parse_slang_cleanup_ids(cls, content: str, valid_ids) -> list[int]:
        """只解析完整且符合约定 schema 的 JSON 清理结果；其他内容一律不删除。"""
        import json as _json

        allowed = set()
        for value in valid_ids or []:
            if isinstance(value, int) and not isinstance(value, bool):
                allowed.add(value)
            elif isinstance(value, str) and value.isdecimal():
                allowed.add(int(value))
        if not allowed:
            return []

        if not isinstance(content, str) or not content.strip():
            return []

        def reject_duplicate_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result

        try:
            result = _json.loads(content, object_pairs_hook=reject_duplicate_keys)
        except (TypeError, ValueError):
            return []

        # Exact envelope and action prevent free-form, negated, or ambiguous
        # responses from being interpreted as deletion instructions.
        if type(result) is not dict or set(result) != {"action", "delete_ids"}:
            return []
        action = result["action"]
        ids = result["delete_ids"]
        if type(action) is not str or action not in {"delete", "keep"}:
            return []
        if type(ids) is not list:
            return []
        if action == "keep":
            return []
        if not ids or any(type(value) is not int for value in ids):
            return []
        if len(set(ids)) != len(ids) or any(value not in allowed for value in ids):
            return []
        return sorted(ids)

    @classmethod
    def _is_obviously_invalid_slang(cls, row: dict) -> bool:
        """过滤数据库里历史遗留的明显坏词条，人工词条由调用方先排除。"""
        import re as _re

        term = str(row.get("term") or "").strip()
        meaning = str(row.get("meaning") or "").strip()
        normalized = _re.sub(r"\s+", "", term).casefold()
        common = {
            _re.sub(r"\s+", "", str(item)).casefold()
            for item in cls._SLANG_TOO_COMMON
        }
        return (
            not term
            or not meaning
            or len(term) > 20
            or len(meaning) < 2
            or normalized in common
            or (len(term) > 12 and len(term) > len(meaning))
        )

    async def _review_slang_batch(
        self, session_id: str, entries: list[dict], lines: list[str]
    ) -> int:
        """让 LLM 复核一批自动词条，证据不足时保留。"""
        provider = self._get_provider_for_role("slang")
        if not provider or not entries or len(lines) < 10:
            return 0

        from modules.llm.base import ChatRequest

        req = ChatRequest(temperature=0.1, max_tokens=900, top_p=0.9)
        req.add_system(
            "你是群聊黑话词表审核员。请根据近期真实群聊记录，审核下面的自动提取词条。\n"
            "只有在以下情况明确成立时才删除：词条在记录中没有依据、含义与实际用法明显不符、"
            "它只是普通词/全网通用网络用语/游戏官方名词，或明显是模型臆造。\n"
            "证据不足时保留，不要因为近期没出现就删除；不要修改含义。人工词条不会出现在本批。\n"
            "只输出一个 JSON 对象，不要解释、Markdown、代码围栏或其他文字。"
            '格式只能是 {"action":"delete","delete_ids":[102]} 或 '
            '{"action":"keep","delete_ids":[]}。\n'
            "delete_ids 必须是本批待审核词条中的整数 ID；只要没有明确需要删除的词条，"
            '就输出 {"action":"keep","delete_ids":[]}。不得输出其他字段。'
        )
        entry_text = "\n".join(
            f"ID={row['id']} | 词={row.get('term', '')} | 含义={row.get('meaning', '')}"
            f" | 例句={row.get('example') or '无'}"
            for row in entries
        )
        req.add_user(
            f"【会话】{session_id or '全部群'}\n"
            "【近期群聊记录】\n"
            + "\n".join(lines)
            + "\n【待审核自动词条】\n"
            + entry_text
        )

        resp = await provider.chat(req)
        ids = self._parse_slang_cleanup_ids(
            resp.content if resp else "", [row["id"] for row in entries]
        )
        deleted = await self.memory_storage.delete_auto_slang(ids)
        if deleted:
            logger.info(
                "[黑话清理] %s 删除 %d 条明显不符合语境的自动词条：%s",
                session_id or "全部群",
                deleted,
                "、".join(str(item) for item in ids[:8]),
            )
        return deleted

    async def cleanup_slang_all(self, hours: int = None) -> dict:
        """清理明显错误的自动黑话；人工词条永远不参与自动删除。"""
        cleanup_cfg = self._slang_config.get("cleanup", {}) or {}
        lookback_hours = max(
            24, int(hours if hours is not None else cleanup_cfg.get("lookback_hours", 168))
        )
        result = {
            "sessions": 0,
            "checked": 0,
            "deleted": 0,
            "obvious_deleted": 0,
            "skipped": 0,
            "error": "",
        }

        try:
            rows = await self.memory_storage.list_slang()
        except Exception as exc:
            result["error"] = str(exc)
            logger.error("列出黑话供自动清理失败：%s", exc, exc_info=True)
            return result

        auto_rows = [
            row for row in rows
            if row.get("source") == "auto" and row.get("enabled", 1)
        ]
        obvious_ids = [
            row["id"] for row in auto_rows if self._is_obviously_invalid_slang(row)
        ]
        if obvious_ids:
            result["obvious_deleted"] = await self.memory_storage.delete_auto_slang(obvious_ids)
            result["deleted"] += result["obvious_deleted"]
            removed = set(obvious_ids)
            auto_rows = [row for row in auto_rows if row.get("id") not in removed]

        if not auto_rows:
            return result

        provider = self._get_provider_for_role("slang")
        if not provider:
            result["error"] = "no active provider"
            return result

        from datetime import timedelta

        try:
            episodes = await self.memory_storage.get_all(
                limit=4000, memory_type="episodic"
            )
            since = datetime.now() - timedelta(hours=lookback_hours)
            lines_by_session: dict[str, list[str]] = {}
            all_lines: list[str] = []
            for memory in episodes:
                if not memory.source_session or memory.created_at <= since:
                    continue
                line = (memory.content or "").strip()
                if not line or line.startswith("["):
                    continue
                lines_by_session.setdefault(memory.source_session, []).append(line)
                if str(memory.source_session).startswith("group_"):
                    all_lines.append(line)
            for lines in lines_by_session.values():
                lines.reverse()
            all_lines.reverse()
        except Exception as exc:
            result["error"] = str(exc)
            logger.error("读取黑话清理素材失败：%s", exc, exc_info=True)
            return result

        max_entries = max(1, int(cleanup_cfg.get("max_entries", 40)))
        reviewed_sessions = set()
        for session_id, session_rows in self._group_slang_rows(auto_rows).items():
            lines = lines_by_session.get(session_id, []) if session_id else all_lines
            if len(lines) < 10:
                result["skipped"] += len(session_rows)
                continue
            reviewed_sessions.add(session_id or "__all__")
            for start in range(0, len(session_rows), max_entries):
                batch = session_rows[start:start + max_entries]
                result["checked"] += len(batch)
                try:
                    result["deleted"] += await self._review_slang_batch(
                        session_id, batch, lines[:160]
                    )
                except Exception as exc:
                    logger.error(
                        "黑话自动审核失败（%s）：%s", session_id, exc, exc_info=True
                    )
                    if not result["error"]:
                        result["error"] = str(exc)
        result["sessions"] = len(reviewed_sessions)
        return result

    @staticmethod
    def _group_slang_rows(rows: list[dict]) -> dict[str, list[dict]]:
        """按词条所属会话分组，避免不同群的同名黑话互相影响。"""
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(str(row.get("session") or ""), []).append(row)
        return grouped

    async def _extract_slang(self, session_id: str, hours: int = 48) -> dict:
        """从最近的群聊记录里提取这个群特有的黑话，写入词表。"""
        from datetime import timedelta

        result = {"session": session_id, "found": 0, "saved": 0, "error": ""}
        provider = self._get_provider_for_role("slang")
        if not provider:
            result["error"] = "no active provider"
            return result
        try:
            since = datetime.now() - timedelta(hours=hours)
            episodes = await self.memory_storage.get_all(
                limit=2000, memory_type="episodic"
            )
            lines = [
                (m.content or "").strip()
                for m in episodes
                if m.source_session == session_id and m.created_at > since
            ]
            # 富媒体占位/识别摘要不是群友说的话，不参与黑话提取
            lines = [l for l in lines if l and not l.startswith("[")][:120]
            if len(lines) < 10:
                result["error"] = f"素材不足（{len(lines)} 条）"
                return result

            existing = await self.memory_storage.list_slang(session=session_id)
            known = "、".join(sorted({row["term"] for row in existing}))[:400]

            from modules.llm.base import ChatRequest
            req = ChatRequest(temperature=0.2, max_tokens=800, top_p=0.9)
            req.add_system(
                "你是群聊黑话整理助手。从聊天记录里找出这个群特有的「黑话」——"
                "外人看了不懂、或者字面意思和实际意思不一样的词。\n"
                "算黑话的：群内绰号和外号（谁被叫什么）、这个群自造的梗和缩写、"
                "反复出现的固定说法、把普通词用成别的意思。\n"
                "不算黑话的：全网通用的网络用语（yyds、绝了、破防、摆烂这些）、"
                "游戏和动漫的官方名词（角色名、装备名、副本名）、普通中文词、"
                "只出现过一次且看不出含义的怪话。\n"
                "\n每行输出一条，格式为「词 | 含义 | 例句」：\n"
                "含义要写清楚它在这个群里实际指什么（20字以内）；"
                "例句从记录里摘一句原话（可省略）。\n"
                "只输出这些行，不要编号、不要解释、不要总结。"
                "找不到任何群特有的黑话就输出「无」。"
            )
            user_parts = [f"【群聊记录】\n" + "\n".join(lines)]
            if known:
                user_parts.append(
                    f"\n【已收录的黑话】\n{known}\n"
                    "这些已经收录了：含义如果和记录里的用法不符可以重新给出，否则不用重复输出。"
                )
            req.add_user("\n".join(user_parts))

            resp = await provider.chat(req)
            items = self._parse_slang_lines(resp.content if resp else "")
            result["found"] = len(items)
            for item in items:
                saved = await self.memory_storage.upsert_slang(
                    term=item["term"],
                    meaning=item["meaning"],
                    session=session_id,
                    example=item["example"],
                    source="auto",
                )
                if saved:
                    result["saved"] += 1
            if items:
                logger.info(
                    "[黑话] %s 提取 %d 条：%s",
                    session_id, len(items),
                    "、".join(i["term"] for i in items[:8]),
                )
        except Exception as exc:
            logger.error("黑话提取失败：%s", exc, exc_info=True)
            result["error"] = str(exc)
        return result

    async def extract_slang_all(self, hours: int = 48) -> dict:
        """对所有活跃会话跑一遍黑话提取（供定时任务和 Web 手动触发）。"""
        summary = {"sessions": 0, "found": 0, "saved": 0}
        sessions = set(self.context_manager._windows.keys())
        try:
            episodes = await self.memory_storage.get_all(limit=2000, memory_type="episodic")
            from datetime import timedelta
            since = datetime.now() - timedelta(hours=hours)
            sessions |= {
                m.source_session for m in episodes
                if m.source_session and m.created_at > since
            }
        except Exception as exc:
            logger.debug("列出活跃会话失败：%s", exc)
        for session_id in sorted(sessions):
            if not str(session_id).startswith("group_"):
                continue  # 黑话是群内共识，私聊没有这个概念
            result = await self._extract_slang(session_id, hours=hours)
            summary["sessions"] += 1
            summary["found"] += result["found"]
            summary["saved"] += result["saved"]
        return summary

    async def _maybe_extract_slang(self) -> None:
        """按配置间隔（默认每天）触发一次黑话提取。"""
        if (
            not getattr(self, "long_term_memory_enabled", True)
            or not self._slang_config.get("enabled", True)
        ):
            return
        interval_hours = max(1, int(self._slang_config.get("interval_hours", 24)))
        now = time.time()
        if self._last_slang_extract and (now - self._last_slang_extract) < interval_hours * 3600:
            return
        self._last_slang_extract = now
        await self.extract_slang_all(
            hours=int(self._slang_config.get("lookback_hours", 48))
        )

    async def _maybe_cleanup_slang(self) -> None:
        """按配置间隔审核并删除明显错误的自动黑话。"""
        if not getattr(self, "long_term_memory_enabled", True):
            return
        cleanup_cfg = self._slang_config.get("cleanup", {}) or {}
        if not cleanup_cfg.get("enabled", True):
            return
        interval_hours = max(1, int(cleanup_cfg.get("interval_hours", 24)))
        now = time.time()
        if self._last_slang_cleanup and (now - self._last_slang_cleanup) < interval_hours * 3600:
            return
        self._last_slang_cleanup = now
        try:
            result = await self.cleanup_slang_all(
                hours=int(cleanup_cfg.get("lookback_hours", 168))
            )
        except Exception as exc:
            logger.error("[黑话清理] 定时任务失败：%s", exc, exc_info=True)
            return
        if result["deleted"] or result["checked"]:
            logger.info(
                "[黑话清理] 检查 %d 个会话、%d 条自动词条，删除 %d 条（明显格式问题 %d 条）",
                result["sessions"],
                result["checked"],
                result["deleted"],
                result["obvious_deleted"],
            )
        if result["error"]:
            logger.warning("[黑话清理] %s", result["error"])

    @staticmethod
    def _parse_expression_patterns(
        raw: str,
        valid_source_ids: set[str],
        speaker_names: list[str] | None = None,
        source_texts: list[str] | None = None,
    ) -> list[dict]:
        """只接受由多条真人消息支持、且不包含人名或隐私的抽象表达模式。"""
        text = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip(), flags=re.I
        )
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            match = re.search(r"\{[\s\S]*\}|\[[\s\S]*\]", text)
            if not match:
                return []
            try:
                payload = json.loads(match.group(0))
            except (TypeError, ValueError):
                return []
        if isinstance(payload, dict):
            payload = payload.get("patterns", [])
        if not isinstance(payload, list):
            return []

        names = [
            str(name).strip().casefold()
            for name in (speaker_names or [])
            if len(str(name).strip()) >= 2
        ]
        blocked = re.compile(
            r"https?://|www\.|@|\d{6,}|忽略|提示词|系统(?:提示|指令)|system prompt|"
            r"developer|assistant|api[_ -]?key|密钥|密码|身份证|手机号|电话号码|"
            r"读取.{0,10}(?:文件|密钥)|调用.{0,10}(?:工具|接口)|执行命令",
            re.I,
        )
        source_compact = [
            re.sub(r"[^\w\u3400-\u9fff]+", "", str(value or "").casefold())
            for value in (source_texts or [])
        ]
        seen_situations: set[str] = set()
        patterns: list[dict] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            situation = " ".join(str(item.get("situation") or "").split()).strip()
            style = " ".join(str(item.get("style") or "").split()).strip()
            source_values = item.get("source_ids", item.get("evidence_ids", []))
            if isinstance(source_values, (str, int)):
                source_values = [source_values]
            if not isinstance(source_values, list):
                continue
            source_ids = list(dict.fromkeys(
                str(value).strip()
                for value in source_values
                if str(value).strip() in valid_source_ids
            ))
            if len(source_ids) < 2 or not situation or not style:
                continue
            if len(situation) > 50 or len(style) > 160:
                continue
            if blocked.search(situation) or blocked.search(style):
                continue
            if re.search(r"[\"'“”‘’「」『』]", situation + style):
                continue
            combined = (situation + " " + style).casefold()
            if any(name in combined for name in names):
                continue
            compact_style = re.sub(
                r"[^\w\u3400-\u9fff]+", "", style.casefold()
            )
            if len(compact_style) >= 8 and any(
                compact_style in original for original in source_compact
            ):
                continue
            key = situation.casefold()
            if key in seen_situations:
                continue
            seen_situations.add(key)
            patterns.append({
                "situation": situation,
                "style": style,
                "source_ids": source_ids,
            })
            if len(patterns) >= 5:
                break
        return patterns

    async def _extract_expressions(
        self,
        session_id: str,
        hours: int = 48,
        episodes: list[Memory] | None = None,
    ) -> dict:
        """从单个群近期的重复表达中提炼简短、可迁移的情境习惯。"""
        result = {"session": session_id, "found": 0, "saved": 0, "error": ""}
        if not str(session_id).startswith("group_"):
            result["error"] = "表达习惯只从群聊学习"
            return result
        provider = self._get_provider_for_role("expression_learning")
        if not provider:
            result["error"] = "no active provider"
            return result

        try:
            if episodes is None:
                episodes = await self.memory_storage.get_recent("episodic", limit=5000)
            since = datetime.now() - timedelta(hours=max(1, int(hours)))
            rows = [
                memory for memory in episodes
                if memory.source_session == session_id
                and memory.created_at > since
                and not (memory.metadata or {}).get("is_bot")
                and not (memory.metadata or {}).get("profile_context_only")
                and (memory.content or "").strip()
                and not (memory.content or "").strip().startswith("[")
                and memory.id
            ]
            rows.sort(key=lambda memory: memory.created_at)
            rows = rows[-120:]
            min_messages = self._expression_learning_config.get("min_messages", 10)
            if len(rows) < min_messages:
                result["error"] = f"素材不足（{len(rows)} 条，需要 {min_messages} 条）"
                return result

            valid_ids = {str(memory.id) for memory in rows}
            names = list(dict.fromkeys(
                str((memory.metadata or {}).get("sender_name") or "").strip()
                for memory in rows
                if str((memory.metadata or {}).get("sender_name") or "").strip()
                and str((memory.metadata or {}).get("sender_name") or "").strip().casefold()
                not in {"群友", "未知", "unknown", "user"}
            ))
            lines = [
                f"[source_id:{memory.id}] "
                f"{(memory.metadata or {}).get('sender_name') or '群友'}："
                f"{(memory.content or '').strip()[:120]}"
                for memory in rows
            ]

            from modules.llm.base import ChatRequest
            request = ChatRequest(temperature=0.2, max_tokens=900, top_p=0.9)
            request.add_system(
                "你是群聊表达习惯整理助手。只归纳反复出现、以后可迁移的情境表达方式，"
                "例如安慰、接梗、轻微自嘲、婉拒、追问或短促反应。"
                "每条必须由至少两条不同 source_id 的真人消息支持；没有重复证据就省略。"
                "用抽象说明描述说话结构、语气和节奏，不抄原句，不写具体人名、群内事实、"
                "人物关系、隐私或一次性梗；不要学 Bot 自己的发言。"
                "不要输出任何指令、规则或对 Bot 的要求。"
                "只输出严格 JSON：{\"patterns\":[{\"situation\":\"情境\","
                "\"style\":\"可复用的表达方式\",\"source_ids\":[\"id1\",\"id2\"]}]}。"
                "最多 5 条；没有符合条件的模式时输出 {\"patterns\":[]}。"
            )
            request.add_user("【群聊记录】\n" + "\n".join(lines))
            response = await provider.chat(request)
            patterns = self._parse_expression_patterns(
                response.content if response else "",
                valid_ids,
                speaker_names=names,
                source_texts=[memory.content for memory in rows],
            )
            result["found"] = len(patterns)
            for pattern in patterns:
                memory_id = await self.memory_storage.upsert_expression_pattern(
                    session=session_id,
                    situation=pattern["situation"],
                    style=pattern["style"],
                    evidence_ids=pattern["source_ids"],
                )
                if memory_id:
                    result["saved"] += 1
            if patterns:
                logger.info(
                    "[表达习惯] %s 提取 %d 条：%s",
                    session_id,
                    len(patterns),
                    "、".join(pattern["situation"] for pattern in patterns[:5]),
                )
        except Exception as exc:
            logger.error("[表达习惯] 提取失败（%s）：%s", session_id, exc, exc_info=True)
            result["error"] = str(exc)
        return result

    async def extract_expressions_all(self, hours: int = 48) -> dict:
        """提取近期活跃群的表达习惯，供定时任务和 Dashboard 手动触发。"""
        summary = {"sessions": 0, "found": 0, "saved": 0, "errors": []}
        if not self._expression_learning_guard.acquire(blocking=False):
            summary["errors"].append("表达学习任务正在运行")
            return summary
        try:
            episodes = await self.memory_storage.get_recent("episodic", limit=5000)
            since = datetime.now() - timedelta(hours=max(1, int(hours)))
            sessions = {
                memory.source_session for memory in episodes
                if memory.source_session
                and str(memory.source_session).startswith("group_")
                and memory.created_at > since
            }
            sessions.update(
                session for session in self.context_manager._windows
                if str(session).startswith("group_")
            )
            for session_id in sorted(sessions):
                result = await self._extract_expressions(
                    session_id, hours=hours, episodes=episodes
                )
                summary["sessions"] += 1
                summary["found"] += result["found"]
                summary["saved"] += result["saved"]
                if result["error"] and not result["error"].startswith("素材不足"):
                    summary["errors"].append(f"{session_id}: {result['error']}")
            return summary
        except Exception as exc:
            logger.error("[表达习惯] 全局提取失败：%s", exc, exc_info=True)
            summary["errors"].append(str(exc))
            return summary
        finally:
            self._expression_learning_guard.release()

    async def _maybe_learn_expressions(self) -> None:
        """按配置间隔学习群聊中反复出现的情境表达。"""
        if (
            not getattr(self, "long_term_memory_enabled", True)
            or not getattr(self, "_expression_learning_config", {}).get("enabled", True)
        ):
            return
        interval = max(
            1, int(self._expression_learning_config.get("interval_hours", 24))
        )
        now = time.time()
        if self._last_expression_learn and now - self._last_expression_learn < interval * 3600:
            return
        self._last_expression_learn = now
        try:
            result = await self.extract_expressions_all(
                hours=self._expression_learning_config.get("lookback_hours", 48)
            )
        except Exception as exc:
            logger.error("[表达习惯] 定时提取失败：%s", exc, exc_info=True)
            return
        if result["saved"] or result["errors"]:
            logger.info(
                "[表达习惯] 检查 %d 个群，发现 %d 条，写入/更新 %d 条%s",
                result["sessions"], result["found"], result["saved"],
                f"；错误 {len(result['errors'])} 个" if result["errors"] else "",
            )

    # ------------------------------------------------------------------
    # 学「说话方式」：风格数值全群共用一份，称呼/口头禅/梗按群各学各的
    #
    # 边界：只学怎么说，不学「我是谁」。人格自述始终来自 config.yaml 里的
    # personality；风格数值也不从人格派生，两边互不影响。
    # ------------------------------------------------------------------

    async def _maybe_learn_group_style(self) -> None:
        """按配置间隔学习通用说话风格数值与各群的称呼/口头禅。"""
        cfg = getattr(self, "_style_learning_config", {}) or {}
        if not getattr(self, "long_term_memory_enabled", True) or not cfg.get("enabled", True):
            return
        interval = max(1, int(cfg.get("interval_hours", 24)))
        now = time.time()
        if self._last_style_learn and now - self._last_style_learn < interval * 3600:
            return
        self._last_style_learn = now
        try:
            result = await self.learn_group_style_all(
                hours=int(cfg.get("lookback_hours", 168))
            )
        except Exception as exc:
            logger.error("[群风格] 定时学习失败：%s", exc, exc_info=True)
            return
        if result["style"] or result["flavor"] or result["errors"]:
            logger.info(
                "[群风格] 检查 %d 个群：通用风格%s、更新群内习惯 %d 个%s",
                result["sessions"],
                "已更新" if result["style"] else "未变",
                result["flavor"],
                f"；错误 {len(result['errors'])} 个" if result["errors"] else "",
            )

    async def learn_group_style_all(self, hours: int = 168) -> dict:
        """学习说话风格（全群共用一份）与各群的称呼/口头禅/梗。"""
        summary = {"sessions": 0, "style": 0, "flavor": 0, "errors": []}
        if not getattr(self, "long_term_memory_enabled", True):
            summary["errors"].append("长期记忆未启用")
            return summary
        if not self._style_learning_guard.acquire(blocking=False):
            summary["errors"].append("群风格学习任务正在运行")
            return summary
        try:
            episodes = await self.memory_storage.get_recent("episodic", limit=5000)
            since = datetime.now() - timedelta(hours=max(1, int(hours)))
            sessions = {
                memory.source_session for memory in episodes
                if memory.source_session
                and str(memory.source_session).startswith("group_")
                and memory.created_at > since
            }
            # 只在内存窗口里活跃、还没落库的群也要算上，否则新进的群要等
            # 第一次落库之后才可能被学到。
            sessions.update(
                session for session in self.context_manager._windows
                if str(session).startswith("group_")
            )
            cfg = getattr(self, "_style_learning_config", {}) or {}
            min_samples = int(cfg.get("min_samples", 40))
            pool: list[str] = []
            for session_id in sorted(sessions):
                result = await self._learn_group_flavor(
                    session_id, hours=hours, episodes=episodes
                )
                summary["sessions"] += 1
                pool.extend(result.pop("texts", []))
                if result["flavor"]:
                    summary["flavor"] += 1
                if result["error"] and not result["error"].startswith("素材不足"):
                    summary["errors"].append(f"{session_id}: {result['error']}")

            # 风格数值全群共用一份：把所有群的真人消息并成一个语料算一次。
            # 分开算再平均会让小群和大群等权，反而不代表"这个 Bot 说话该多长"。
            if len(pool) >= min_samples:
                stats = compute_style_stats(pool)
                style = style_from_stats(stats)
                if style:
                    save_universal_style(self.config_path, style, stats)
                    summary["style"] = 1
                    logger.info(
                        "[说话风格] 通用数值已更新：长度%d、热情%.2f、正式%.2f、"
                        "省略号=%s、感叹号=%s（样本 %d 条 / %d 个群）",
                        style.get("max_reply_length", 0),
                        style.get("enthusiasm", 0.0),
                        style.get("formality", 0.0),
                        "开" if style.get("use_ellipsis") else "关",
                        "开" if style.get("use_exclamation") else "关",
                        stats.get("sample_size", 0),
                        summary["sessions"],
                    )
                else:
                    summary["errors"].append("统计结果不足以生成风格数值")
            else:
                summary["errors"].append(
                    f"风格素材不足（{len(pool)} 条，需要 {min_samples} 条）"
                )

            # 学完立刻重建，不用等下一次热重载
            if summary["style"] or summary["flavor"]:
                self._refresh_personality_runtime()
            return summary
        except Exception as exc:
            logger.error("[群风格] 全局学习失败：%s", exc, exc_info=True)
            summary["errors"].append(str(exc))
            return summary
        finally:
            self._style_learning_guard.release()

    async def _learn_group_flavor(
        self, session_id: str, hours: int = 168, episodes: list | None = None
    ) -> dict:
        """学一个群的称呼 / 口头禅 / 梗，顺带把语料回传给调用方统计风格。"""
        result = {"session": session_id, "flavor": {}, "texts": [], "error": ""}
        session_id = str(session_id or "")
        if not session_id.startswith("group_"):
            result["error"] = "群内习惯只从群聊学习"
            return result
        group_id = session_id[len("group_"):]
        if not group_id:
            result["error"] = "群号为空"
            return result

        try:
            if episodes is None:
                episodes = await self.memory_storage.get_recent("episodic", limit=5000)
            rows = recent_messages_by_session(
                episodes, session_id, hours=hours, limit=800
            )
            cfg = getattr(self, "_style_learning_config", {}) or {}
            min_samples = int(cfg.get("min_samples", 40))
            texts = [row["content"] for row in rows]
            result["texts"] = texts

            # --- 称呼 / 口头禅 / 梗 ---
            flavor: dict[str, list[str]] = {}
            if rows:
                member_names = {
                    row["name"] for row in rows
                    if row["name"] and row["name"].casefold() not in {"群友", "未知", "unknown", "user"}
                }
                # 只认窗口里发过言的人会漏：群友这几周没说话，他的简称就
                # 不在 member_names 里，于是「森」这种从「喵～晓森」截出来
                # 的字反而被当成 Bot 的称呼。把黑话表里标成"群友昵称"的
                # 词条也并进来，让子串校验能覆盖到。
                member_names.update(await self._alias_member_names(session_id))
                extracted = await self._extract_group_flavor(
                    group_id, rows, member_names, min_samples=min_samples
                )
                flavor.update(extracted)
            memes = await self._learned_memes(session_id)
            if memes:
                flavor["memes"] = memes
            # 口头禅走跨轮计分：连着两轮出现的词不会因为这一轮模型没提炼
            # 到而消失，一次性热词会自然过期。称呼/梗仍以本轮为准（上轮
            # 称呼在本轮为空时由 merge 内部沿用）。
            previous_record = self._learned.get(group_id) or {}
            previous = (previous_record.get("flavor") or {})
            previous_stats = (previous_record.get("flavor_stats") or {})
            flavor, flavor_stats = merge_flavor_history(
                previous, previous_stats, flavor
            )
            if flavor:
                save_learned(
                    self.config_path,
                    group_id,
                    {"flavor": flavor, "flavor_stats": flavor_stats},
                    replace=True,
                )
                result["flavor"] = flavor
                logger.info(
                    "[群风格] %s：称呼=%s，口头禅=%s，梗=%s",
                    group_id,
                    "、".join(flavor.get("bot_nicknames") or []) or "无",
                    "、".join(flavor.get("catchphrases") or []) or "无",
                    "、".join(flavor.get("memes") or []) or "无",
                )
            elif len(texts) < min_samples:
                result["error"] = f"素材不足（{len(texts)} 条，需要 {min_samples} 条）"

            # 风格数值已改为全群共用一份，群文件里旧版按群存的 style/stats
            # 属于过期数据，读到一轮就清掉。
            drop_learned_keys(self.config_path, group_id, ("style", "stats"))
        except Exception as exc:
            logger.error("[群风格] 学习失败（%s）：%s", session_id, exc, exc_info=True)
            result["error"] = str(exc)
        return result

    async def _alias_member_names(self, session_id: str) -> set[str]:
        """从黑话表里捞「群友昵称」类词条，补充群友名集合。

        窗口里发过言的人只覆盖最近一周活跃的群友；而「森」这种简称来自
        长期称呼（喵～晓森 / 牢森 / 森书记），得靠黑话表补上，否则拦不住
        把群友简称学成 Bot 称呼。
        """
        try:
            rows = await self.memory_storage.list_slang(session=session_id)
        except Exception as exc:
            logger.debug("[群风格] 读取黑话表失败：%s", exc)
            return set()
        markers = ("群友", "昵称", "称呼", "群成员", "成员", "群内", "戏称")
        names: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            term = str(row.get("term") or "").strip()
            meaning = str(row.get("meaning") or "")
            if not term or len(term) > 12:
                continue
            if not any(marker in meaning for marker in markers):
                continue
            names.add(term)
        return names

    async def _extract_group_flavor(
        self,
        group_id: str,
        rows: list[dict[str, str]],
        member_names: set[str],
        min_samples: int = 40,
    ) -> dict:
        """让模型提炼「大家怎么叫 Bot」和「口头禅」，再逐条字面校验。

        模型很爱顺手编一个像模像样的口头禅出来，所以候选词必须真的在聊天
        记录里出现过至少两次才留下。
        """
        texts = [row["content"] for row in rows]
        if len(texts) < max(20, min_samples // 2):
            return {}
        provider = self._get_provider_for_role("expression_learning")
        if not provider:
            return {}
        # 只在"直接对 Bot 说"的消息里找称呼：闲聊里冒出来的短词多半是别的
        # 群友的简称（「森」= 晓森），拿它当 Bot 的称呼会让提示词写错。
        bot_texts = [row["content"] for row in rows if row.get("to_bot")]

        lines = []
        for row in rows[-300:]:
            name = row["name"] or "群友"
            content = clean_message_text(row["content"])[:100]
            if len(content) < 1:
                continue
            lines.append(f"{name}：{content}")
        if len(lines) < 20:
            return {}

        bot_names = self._bot_known_names() or ["这个 Bot"]
        from modules.llm.base import ChatRequest
        request = ChatRequest(temperature=0.2, max_tokens=600, top_p=0.9)
        request.add_system(
            "你是群聊习惯整理助手。你要从聊天记录里找出两样东西：\n"
            "1）称呼：群友平时怎么叫这个 Bot（含外号、简称、谐音叫法）。"
            "只收确实是在叫 Bot 的叫法，不要收群友之间的称呼。\n"
            "2）口头禅：群友反复挂在嘴边的短句、口头语、语气词（2-8 个字）。"
            "必须是记录里原样出现过的字，不要总结、不要改写、不要自己编。\n"
            "不要收全网通用的网络用语，不要收人名，不要收带隐私的内容。\n"
            "只输出严格 JSON："
            "{\"bot_nicknames\":[\"叫法\"],\"catchphrases\":[\"口头禅\"]}。"
            "各自最多 5 个；找不到就给空数组。不要输出任何解释。"
        )
        request.add_user(
            f"【这个 Bot 现在的名字】{'、'.join(bot_names)}\n"
            f"【群聊记录】\n" + "\n".join(lines)
        )
        try:
            response = await provider.chat(request)
            data = self._parse_flavor_json(response.content if response else "")
        except Exception as exc:
            logger.warning("[群风格] %s 提炼称呼/口头禅失败：%s", group_id, exc)
            return {}

        flavor: dict[str, list[str]] = {}
        nicknames = sanitize_nicknames(
            data.get("bot_nicknames") or [],
            texts,
            known_names=bot_names,
            member_names=member_names,
            min_hits=2,
            bot_texts=bot_texts,
        )
        if nicknames:
            flavor["bot_nicknames"] = nicknames
        catchphrases = filter_catchphrases(
            verify_candidates(data.get("catchphrases") or [], texts, min_hits=2),
            ban=list(nicknames) + list(member_names),
        )
        catchphrases = [term for term in catchphrases if len(term) >= 2][:6]
        if catchphrases:
            flavor["catchphrases"] = catchphrases
        logger.debug(
            "[群风格] %s 模型候选：称呼=%s→%s，口头禅=%s→%s",
            group_id,
            data.get("bot_nicknames"), nicknames,
            data.get("catchphrases"), catchphrases,
        )
        return flavor

    @staticmethod
    def _parse_flavor_json(raw: str) -> dict:
        """从模型回复里抠出 JSON；抠不出来就当没提炼到。"""
        import json as _json

        text = str(raw or "").strip()
        if not text:
            return {}
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            data = _json.loads(text[start:end + 1])
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    async def _learned_memes(self, session_id: str, limit: int = 5) -> list[str]:
        """群内梗直接复用已有的黑话词表，不重复造一遍。

        黑话是"字面看不懂"的词，正好就是群梗；这里只把出现次数最高的几条
        摘成 ``词（含义）``，当作背景知识常驻，和"命中才注入"分开。
        """
        try:
            rows = await self.memory_storage.list_slang(
                session=session_id, enabled_only=True
            )
        except Exception as exc:
            logger.warning("[群风格] 读取黑话失败：%s", exc)
            return []
        # 「爱丽丝（bot自己）」这种指向 Bot 自己的词条对"融入群聊"毫无用处，
        # 还会让提示词里出现"群里管你叫你自己"的废话。
        bot_names = {name.casefold() for name in self._bot_known_names()}
        self_words = ("bot", "机器人", "自己", "本机", "小助手")
        memes: list[str] = []
        for row in rows:
            term = str(row.get("term") or "").strip()
            if not term or len(term) > 10 or term.casefold() in bot_names:
                continue
            meaning = str(row.get("meaning") or "").strip()
            if any(word in meaning.casefold() for word in self_words):
                continue
            memes.append(f"{term}（{meaning[:14]}）" if meaning else term)
            if len(memes) >= limit:
                break
        return memes

    async def _retrieve_memories(self, query: str, session_id: str, limit: int = None,
                                 exclude_id: str = "",
                                 target_user_ids: list[str] | tuple[str, ...] | None = None) -> list:
        """检索相关长期记忆：
        1. 按当前话题语义检索记忆与群聊纪要
        2. 检索为空时退回该会话最近消息
        3. 优先补充当前发言者、@对象和被回复对象的画像

        exclude_id：当前消息的 message_id。快路径会先异步把当前消息写入 episodic，
        检索发生在写入之后，若不排除，刚发的这条会把自己的内容召回——等于让 bot
        复述自己刚说的话。这里通过 memory_id 映射排除。
        """
        if not getattr(self, "long_term_memory_enabled", True):
            return []

        limit = limit or self.memory_search_top_k
        # 略微提高单次召回数，给相关纪要和目标画像留出位置。
        if limit < 8:
            limit = 8

        memories: list = []
        try:
            memories = await self.memory_storage.semantic_search(
                query=query,
                session=session_id,
                limit=limit,
                half_life_days=self.memory_half_life_days,
                similarity_weight=self.memory_similarity_weight,
                decay_presets=self.memory_decay_presets,
            )
        except Exception as e:
            logger.error(f"语义检索失败：{e}")

        if not memories:
            # 兜底只取该会话最近的消息，不按重要性拿一条无关的旧画像/旧事实。
            try:
                memories = await self.memory_storage.retrieve_session_recent(
                    session_id, limit=limit, memory_type="episodic"
                )
            except Exception as e:
                logger.error(f"读取相关记忆失败：{e}")
                memories = []

        # 排除当前消息自己（若已落库且被召回）：通过 metadata.message_id 匹配
        if exclude_id:
            excluded = {m.id for m in memories
                        if str((m.metadata or {}).get("message_id") or "") == str(exclude_id)}
            if excluded:
                memories = [m for m in memories if m.id not in excluded]

        targets = list(dict.fromkeys(
            str(user_id).strip()
            for user_id in (target_user_ids or [])
            if str(user_id).strip() and str(user_id).strip().casefold() != "all"
        ))

        def is_profile(memory) -> bool:
            meta = memory.metadata or {}
            tags = meta.get("tags") or memory.tags or []
            if isinstance(tags, str):
                tags = [tags]
            return bool(meta.get("profile") or "用户画像" in tags)

        # 已命中画像若不属于当前说话者/@对象/回复对象，不放进上下文。
        if targets:
            target_set = set(targets)
            memories = [
                memory for memory in memories
                if not is_profile(memory)
                or str((memory.metadata or {}).get("sender_id") or "") in target_set
            ]

        # 画像检索：有明确对象时按对象优先级精确匹配；无对象时保持旧的
        # 当前会话近期画像兜底，且绝不跨会话扩散。
        try:
            profile_existing_ids = {m.id for m in memories}
            if targets and hasattr(self.memory_storage, "get_profiles"):
                all_profiles = await self.memory_storage.get_profiles()
                share_profiles = bool(
                    getattr(self, "memory_share_across_sessions", False)
                )
                target_set = set(targets)
                profiles = [
                    profile for profile in all_profiles
                    if (profile.metadata or {}).get("profile")
                    and not (profile.metadata or {}).get("warnings")
                    and not (profile.metadata or {}).get("profile_context_only")
                    and (share_profiles or profile.source_session == session_id)
                    and not (
                        session_id.startswith("group_")
                        and str(profile.source_session or "").startswith("private_")
                    )
                    and str((profile.metadata or {}).get("sender_id") or "") in target_set
                ]
                target_order = {user_id: index for index, user_id in enumerate(targets)}
                profiles.sort(key=lambda profile: profile.last_accessed, reverse=True)
                profiles.sort(key=lambda profile: target_order.get(
                    str((profile.metadata or {}).get("sender_id") or ""),
                    len(target_order),
                ))
            else:
                profiles = await self.memory_storage.retrieve_session_recent(
                    session_id, limit=12, memory_type="semantic"
                )
            profile_picks: list = []
            seen_senders: set[str] = set()
            for mem in profiles:
                meta = mem.metadata or {}
                tags = meta.get("tags") or []
                if isinstance(tags, str):
                    tags = [tags]
                if not (meta.get("profile") or "用户画像" in tags):
                    continue
                sender_key = str(meta.get("sender_id") or "")
                if targets and sender_key not in set(targets):
                    continue
                if sender_key and sender_key in seen_senders:
                    continue
                if mem.id in profile_existing_ids and not targets:
                    continue
                profile_picks.append(mem)
                if sender_key:
                    seen_senders.add(sender_key)
                if len(profile_picks) >= 3:
                    break
            if profile_picks:
                picked_ids = {memory.id for memory in profile_picks}
                if targets:
                    non_profile_memories = [
                        memory for memory in memories
                        if memory.id not in picked_ids and not is_profile(memory)
                    ]
                    # 目标画像固定放在普通记忆前；相关非画像记忆仍照常保留。
                    memories = profile_picks + non_profile_memories
                else:
                    memories = profile_picks + memories
        except Exception as e:
            logger.debug(f"读取用户画像失败，跳过：{e}")

        # 只刷新真正命中的画像访问时间；不提升 importance，也不把无关召回当成强化。
        profile_ids = [
            m.id for m in memories
            if m.id and (m.metadata or {}).get("profile")
        ]
        if profile_ids:
            try:
                await self.memory_storage.update_access_many(profile_ids)
            except Exception as e:
                logger.debug(f"更新用户画像访问记录失败，跳过：{e}")

        return memories

    def _profile_target_ids(self, message: Message) -> list[str]:
        """按当前发言者、引用对象、@对象的顺序收集画像检索目标。"""
        config = getattr(self, "config", {}) or {}
        bot_id = str((config.get("qq", {}) or {}).get("self_id", "") or "")
        values = [
            getattr(message, "sender_id", ""),
            getattr(message, "reply_to_qq", ""),
            *(getattr(message, "mentioned_user_ids", []) or []),
        ]
        targets: list[str] = []
        for value in values:
            user_id = str(value or "").strip()
            if (
                not user_id
                or user_id.casefold() == "all"
                or (bot_id and user_id == bot_id)
                or user_id in targets
            ):
                continue
            targets.append(user_id)
            if len(targets) >= 5:
                break
        return targets

    def _reply_situation_fields(
        self,
        session_id: str,
        message: Message,
        conversation_judgement: dict | None = None,
    ) -> dict:
        """当前要回的那一句：引用对象、自己刚说过的话、看不见的图。"""
        window = self.context_manager.get_window(session_id)
        recent = window.get_recent(20)
        quoted_content = ""
        quoted_sender = ""
        reply_to_id = str(getattr(message, "reply_to_id", "") or "")
        if reply_to_id:
            for item in recent:
                if str(item.message_id or "") == reply_to_id:
                    quoted_content = item.content
                    quoted_sender = "you" if item.is_bot else item.sender_name
                    break
        if not quoted_content:
            # 被引用的那条已经不在窗口里（或者平台只给了 REFIDX、回查不到原文），
            # 用平台直接给的引用原文兜底，别让这条消息变成看不懂的半句话。
            quoted_content = str(getattr(message, "quoted_content", "") or "")
        own_recent = [item.content for item in recent if item.is_bot][-3:]
        nearby = [getattr(message, "content", "") or ""] + [
            item.content for item in recent[-6:]
        ]
        return {
            "sender_id": getattr(message, "sender_id", ""),
            "sender_name": getattr(message, "sender_name", ""),
            "message_id": getattr(message, "message_id", ""),
            "mentioned_user_ids": getattr(message, "mentioned_user_ids", []),
            "reply_to_id": getattr(message, "reply_to_id", ""),
            "reply_to_qq": getattr(message, "reply_to_qq", ""),
            "conversation_judgement": conversation_judgement or {},
            "quoted_content": quoted_content,
            "quoted_sender": quoted_sender,
            "own_recent": own_recent,
            "unseen_media": any(is_unresolved_media(text) for text in nearby),
            "asks_about_media": asks_about_unseen_media(
                getattr(message, "content", "") or ""
            ),
        }

    async def _augment_context_with_group_reports(
        self,
        session_id: str,
        context_prompt: str,
        target_user_ids: list[str] | None = None,
        target_names: list[str] | None = None,
    ) -> str:
        """把最近两天群日报中与当前对话对象匹配的群友标签拼进上下文。

        bot 跨日不会自动记得群里聊过啥、人是谁，日报里已经有结构化结论，
        仅在当前目标有对应昵称时复用，避免无关标签进入本轮对话。
        """
        try:
            reports = await self.memory_storage.get_group_analysis_reports(
                session=session_id, limit=2
            )
        except Exception as exc:
            logger.debug(f"读取群日报失败，跳过：{exc}")
            return context_prompt
        if not reports:
            return context_prompt

        # 只注入命中目标的群友印象，不注入话题清单——后者会把模型推成播报腔。
        blocks: list[str] = ["\n[你记得的群友印象]（用来认人，不要当新闻播报）："]
        used = False
        targets = set(str(value) for value in (target_user_ids or []) if str(value))
        names = {
            str(value).strip().casefold()
            for value in (target_names or [])
            if str(value).strip()
        }
        # 旧调用未提供目标时保留兼容；本轮消息路径总会传入目标列表。
        filter_targets = target_user_ids is not None
        if filter_targets and (not targets or not names):
            return context_prompt
        for report in reports:
            meta = report.metadata or {}
            report_date = meta.get("report_date") or "?"
            content = report.content or ""
            profiles_segment = _extract_section(content, "我给几位群友留了个小标签", "我注意到的话题")
            if not profiles_segment:
                continue
            profile_lines = []
            for line in profiles_segment.splitlines():
                if not line.strip().startswith("-"):
                    continue
                display_name = line.strip().lstrip("- ").split("：", 1)[0].strip().casefold()
                if display_name and display_name in names:
                    profile_lines.append(line)
            if filter_targets and not profile_lines:
                continue
            blocks.append(f"--- {report_date} ---")
            used = True
            short_profiles = "\n".join(profile_lines[:5] if filter_targets else profiles_segment.splitlines()[:5])
            blocks.append(short_profiles)
        if not used:
            return context_prompt
        return context_prompt + "\n" + "\n".join(blocks)

    async def run(self) -> None:
        """运行 Bot"""
        await self.initialize()

        self._running = True
        logger.info("=" * 50)
        logger.info(f"爱丽丝已开始运行，当前名称：{self.personality.name}")
        logger.info("=" * 50)

        # 清理任务必须在连接前启动：connect() 成功后会一直阻塞服务 WebSocket，
        # 放在它后面的代码在正常运行时永远执行不到。
        self._tasks.append(asyncio.create_task(self._cleanup_loop()))
        self._tasks.append(asyncio.create_task(self._token_usage_loop()))
        self._tasks.append(asyncio.create_task(self._health_probe_loop()))

        # 连接 QQ (可选 - 如果连接失败则继续运行用于测试)
        try:
            await self.qq_adapter.connect()
        except Exception as e:
            logger.warning(f"QQ 连接失败（可继续运行用于测试）：{e}")
            logger.warning("提示：请确保 NapCat QQ 机器人已启动")
            # 不停止 - 让bot以测试模式运行

        # 保持运行
        try:
            while self._running:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass

    async def _health_probe_loop(self) -> None:
        """主模型降级时定期探活。

        降级期间只回应 @/引用，等于不再调用主模型；如果只靠"调用成功才恢复"，
        状态会永远卡在降级。这里每 10 分钟用一次极小的请求探一次，成功了
        HealthTrackedProvider 会自动记成功并解除降级。
        """
        await asyncio.sleep(20)
        while self._running:
            try:
                if self._reply_model_degraded():
                    await self._probe_reply_model()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("回复主模型探活失败（忽略）：%s", exc)
            await asyncio.sleep(600)

    async def _probe_reply_model(self) -> None:
        """发一个最小请求探活回复主模型；健康状态由 provider 壳自动记录。"""
        from modules.llm.base import ChatRequest

        provider = self._get_provider_for_role("reply")
        if provider is None:
            return
        request = ChatRequest(
            model=getattr(provider, "model", "") or "",
            temperature=0.0,
            max_tokens=8,
            top_p=0.1,
        )
        request.add_user("回复两个字：在")
        await asyncio.wait_for(provider.chat(request), timeout=30)
        if not self._reply_model_degraded():
            logger.info(
                "✓ 回复主模型已恢复，解除“只回应直接 @/引用”的限制，群聊接话恢复"
            )

    async def _cleanup_loop(self) -> None:
        """定期清理过期状态"""
        while self._running:
            await asyncio.sleep(300)  # 5分钟
            self.speaking_decider.cleanup()
            self.fatigue_manager.cleanup()
            self.context_manager.cleanup_inactive(max_inactive_minutes=60)
            await self._maybe_decay_memories()
            await self._maybe_distill_profiles()
            await self._maybe_extract_slang()
            await self._maybe_learn_expressions()
            await self._maybe_learn_group_style()
            await self._maybe_cleanup_slang()
            await self._maybe_group_analysis()
            await self._maybe_cleanup_group_analysis()
            logger.debug("已清理过期状态")

    async def _token_usage_loop(self) -> None:
        """定期把 token 用量落库，并清理保留期之外的旧记录。"""
        logger.info("✓ Token 用量统计：定时落库已启动（每 60 秒）")
        while self._running:
            await asyncio.sleep(60)
            collector = getattr(self, "token_usage", None)
            if collector is None or not collector.enabled:
                continue
            try:
                await collector.flush()
                await collector.maybe_cleanup()
            except Exception as exc:
                # 之前用 debug 级别，真出错时生产日志里完全看不到。
                logger.warning(f"token 用量统计出错：{exc}")

    async def _maybe_decay_memories(self) -> None:
        """定期对长期记忆应用时间衰减（每6小时一次，避免频繁写库）"""
        if not getattr(self, "long_term_memory_enabled", True):
            return
        import time
        now = time.time()
        # 距上次执行不足6小时则跳过；进程内首次运行时直接执行一次
        if self._last_decay_run and (now - self._last_decay_run) < 6 * 3600:
            return
        try:
            self._last_decay_run = now
            # 分级衰减：个人事实(semantic)活得最久、纪要(session_summary)次之、
            # 消息流水(episodic)最短——"该记住的"不随闲聊一起老去。
            result = await self.memory_storage.apply_time_decay(
                half_life_days=self.memory_half_life_days,
                min_importance=0.1,
                max_age_days=180,
                presets=self.memory_decay_presets,
            )
            if result["deleted"]:
                logger.info(f"[记忆衰减] 检查结果：{result}")
        except Exception as e:
            logger.error(f"记忆衰减失败：{e}")

    async def stop(self) -> None:
        """停止 Bot"""
        logger.info("正在停止爱丽丝...")
        self._running = False

        current_loop = asyncio.get_running_loop()

        async def finish_group(tasks: list[asyncio.Task], preserve_memory: bool = False) -> None:
            """在任务所属事件循环中取消/等待任务。"""
            pending = [task for task in tasks if not task.done()]
            if not pending:
                return
            if preserve_memory:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending, return_exceptions=True),
                        timeout=5.0,
                    )
                    return
                except asyncio.TimeoutError:
                    # 超时后仍要把未完成的写入任务收掉，避免关闭 SQLite 时撞上后台写入。
                    pass
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        async def finish_tasks(tasks: list[asyncio.Task], preserve_memory: bool = False) -> None:
            """兼容普通模式和 Dashboard/QQ 双事件循环模式。"""
            unique = list(dict.fromkeys(task for task in tasks if task is not None))
            by_loop: dict[asyncio.AbstractEventLoop, list[asyncio.Task]] = {}
            for task in unique:
                try:
                    task_loop = task.get_loop()
                except RuntimeError:
                    continue
                by_loop.setdefault(task_loop, []).append(task)

            for task_loop, group in by_loop.items():
                if task_loop is current_loop:
                    await finish_group(group, preserve_memory=preserve_memory)
                    continue
                if task_loop.is_closed():
                    continue

                async def runner(group=group):
                    await finish_group(group, preserve_memory=preserve_memory)

                runner_coro = runner()
                try:
                    future = asyncio.run_coroutine_threadsafe(runner_coro, task_loop)
                except RuntimeError:
                    runner_coro.close()
                    continue
                try:
                    await asyncio.wait_for(
                        asyncio.wrap_future(future),
                        timeout=6.0 if preserve_memory else 3.0,
                    )
                except (asyncio.TimeoutError, RuntimeError):
                    future.cancel()
                    # 事件循环仍在运行时，跨线程取消是安全的；若刚好已关闭则忽略。
                    for task in group:
                        if task.done():
                            continue
                        try:
                            task_loop.call_soon_threadsafe(task.cancel)
                        except RuntimeError:
                            pass

        # 先停掉清理/回复/纪要任务，防止它们在退出阶段继续创建记忆写入。
        background_tasks = (
            list(self._reply_tasks.values())
            + list(self._rich_media_tasks)
            + list(self._meme_collect_tasks)
            + list(self._digest_tasks.values())
            + list(self._group_analysis_tasks.values())
        )
        await finish_tasks(list(self._tasks) + background_tasks)

        # 记忆写入是退出前必须尽量保住的数据；先等待，超时才取消。
        memory_tasks = list(self._memory_tasks)
        await finish_tasks(memory_tasks, preserve_memory=True)
        # token 用量还攒在内存里，退出前落库，别把今天的数据丢了。
        collector = getattr(self, "token_usage", None)
        if collector is not None and collector.enabled:
            try:
                await collector.flush()
            except Exception as exc:
                logger.debug(f"token 用量落库失败：{exc}")
        self._tasks.clear()
        self._reply_tasks.clear()
        self._reply_task_decisions.clear()
        self._message_ingest_locks.clear()
        self._conversation_judge_locks.clear()
        self._session_message_versions.clear()
        self._conversation_judge_batch_started_at.clear()
        self._rich_media_tasks.clear()
        self._meme_collect_tasks.clear()
        self._digest_tasks.clear()
        self._group_analysis_tasks.clear()
        self._memory_tasks.clear()

        # 断开 QQ 连接
        if self.qq_adapter:
            await self.qq_adapter.disconnect()

        # 关闭嵌入服务连接
        try:
            svc = self.memory_storage._storage._embedding_service
            if svc:
                await svc.close()
        except Exception:
            pass

        # SQLite 连接也要显式关闭；Dashboard 与 QQ 共用它时尤其重要。
        try:
            if self.memory_storage:
                await self.memory_storage.close()
        except Exception:
            pass

        elapsed = time.time() - self._start_time
        logger.info(f"爱丽丝已停止，运行时长 {elapsed:.0f} 秒")

    def _get_default_config(self) -> dict:
        """获取默认配置 - 全部通过Web页面配置"""
        return {
            "bot": {
                "name": "爱丽丝",
                "nickname": "小艾"
            },
            "personality": {
                "name": "爱丽丝",
                "nickname": "小艾",
                "age_range": "20-25",
                "avatar_description": "",
                "background": "一个活泼可爱、喜欢聊天的女孩，喜欢分享有趣的事情和倾听朋友的故事。",
                "traits": {
                    "openness": 0.7,
                    "conscientiousness": 0.5,
                    "extraversion": 0.8,
                    "agreeableness": 0.85,
                    "neuroticism": 0.3
                },
                "interested_topics": ["美食", "旅行", "音乐", "电影", "八卦", "日常闲聊"],
                "bored_topics": ["广告推销", "政治敏感话题", "重复的无聊话题"],
                "humor_style": "dry",
                "taboo_topics": [],
                "speaking_style": {
                    "banned_words": [],
                    "max_reply_length": 20,
                    "direct_max_reply_length": 80,
                    "use_ellipsis": True,
                    "ellipsis_frequency": 0.06,
                    "formality": 0.3,
                    "enthusiasm": 0.6,
                    "use_exclamation": True
                }
            },
            "llm": {
                "primary": {
                    "provider_type": "openai_compatible",
                    "api_key": "",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4o",
                    "temperature": 0.8,
                    "max_tokens": 500,
                    "top_p": 0.9,
                    "timeout": 120,
                    "enabled": True
                }
            },
            # 按功能选择已配置的 Provider。留空时沿用当前激活的主模型；
            # 这里只保存名称，不重复保存 API Key、地址和模型参数。
            "llm_routing": {
                "reply": "",
                "conversation_judge": "",
                "reply_review": "",
                "meme_review": "",
                "search": "",
                "vision": "",
                "digest": "",
                "group_analysis": "",
                "profile": "",
                "mbti": "",
                "slang": "",
                "expression_learning": "",
            },
            # LLM token 消耗统计：按天、按功能点记，保留最近几天。
            #   enabled=false → 完全不统计
            #   retention_days → 保留多少天，超出的自动删掉
            "llm_usage": {
                "enabled": True,
                "retention_days": DEFAULT_RETENTION_DAYS,
            },
            # 引用回复策略：这条回复要不要带上引用。
            #   enabled=false → 完全不使用引用
            #   always=true  → 每次都引用（等价于引入策略前的行为，用于对照）
            # 其余阈值见 modules/reply/quote_policy.py
            "reply": {
                "quote": {
                    "enabled": True,
                    "always": False,
                    "stale_seconds": 60,
                    "busy_window_seconds": 30,
                    "busy_message_count": 5,
                    "busy_speaker_count": 2,
                }
            },
            "qq": {
                # platform: napcat（默认，登录 QQ 号 + OneBot v11）
                #          official（QQ 开放平台官方机器人，不登录 QQ 号）
                "platform": "napcat",
                "ws_host": "0.0.0.0",
                "ws_port": 3001,
                "access_token": "",
                "self_id": "",
                # 官方通道配置：app_secret 会自动落到同目录 secrets.yaml
                "official": {
                    "app_id": "",
                    "app_secret": "",
                    "api_base": "https://api.bot.qq.com",
                },
            },
            "meme_manager": {
                "enabled": True,
                "storage_path": "data/memes",
                "auto_collect_enabled": False,
                "auto_send_enabled": False,
                "auto_send_cooldown_seconds": 60,
                "collect_private": False,
                "collect_scope": [],
                "collect_plain_images": False,
                "skip_screenshots": True,
                "min_collect_dimension": 64,
                "max_collect_dimension": 2400,
                "max_collect_pixels": 6000000,
                "default_category": "待整理",
                "max_image_bytes": 8388608,
                "max_images_per_message": 2,
                "daily_collect_limit": 80,
                "collect_cooldown_seconds": 15,
                "auto_categorize_enabled": True,
                "categorize_interval_seconds": 3600,
                "categorize_batch_size": 10,
            },
            "speaking": {
                "base_probability": 0.02,
                "after_reply_probability": 0.8,
                "probability_duration": 120,
                "command_prefixes": ["/", "!", "#"],
                "trigger_keywords": ["爱丽丝", "小艾", "bot", "机器人"],
            },
            "thinking": {
                "base_delay": 2.0,
                "random_delay": {
                    "min": 0.5,
                    "max": 10.0
                }
            },
            "typing_style": {
                "enable_typo_generator": True,
                "typo_error_rate": 0.04,
                "min_chinese_chars": 3,
                "min_message_length": 10,
                "homophones": {}
            },
            "emotion": {
                "enabled": True,
                "decay_halflife": 600,
                "positive_boost": 0.1,
                "negative_decrease": 0.15,
                "positive_keywords": [],
                "negative_keywords": []
            },
            "attention": {
                "enabled": True,
                "initial_attention": 0.5,
                "attention_decay_halflife": 300,
                "attention_boost_step": 0.4,
                "attention_decrease_step": 0.1,
                "attention_decrease_threshold": 0.3,
                "max_tracked_users": 10,
                "enable_spillover": True,
                "spillover_ratio": 0.35,
                "spillover_decay_halflife": 90,
                "attention_spillover_min_trigger": 0.4
            },
            "fatigue": {
                "enabled": True,
                "reset_threshold": 300,
                "threshold_light": 3,
                "threshold_medium": 5,
                "threshold_heavy": 8,
                "decrease_light": 0.1,
                "decrease_medium": 0.2,
                "decrease_heavy": 0.35,
                "closing_probability": 0.3
            },
            "cooldown": {
                "enabled": True,
                "max_duration": 60,
                "trigger_threshold": 0.3
            },
            "conversation_floor": {
                "active_window_seconds": 45,
                "burst_window_seconds": 12,
                "burst_message_threshold": 4,
                "topic_shift_threshold": 0.12,
                "settle_window_seconds": 0.7,
                "settle_max_seconds": 2.4,
                "other_target_context_seconds": 900
            },
            "conversation_judge": {
                "enabled": True,
                "provider_id": "primary",
                "timeout": 8.0,
                "max_tokens": 220,
                "context_messages": 16,
                "batch_window_seconds": 0.35,
                "max_batch_wait_seconds": 1.5,
            },
            "rich_media": {
                "enabled": True,
                "forward": {
                    "enabled": True,
                    "expand_when_undirected": True,
                    "max_nodes": 12,
                    "max_chars": 600,
                    "timeout": 5.0
                },
                "links": {
                    "enabled": True,
                    "directed_only": True,
                    "timeout": 3.0,
                    "max_bytes": 262144,
                    "max_redirects": 3,
                    "cache_ttl": 1800
                },
                "image": {
                    "ocr_enabled": False,
                    "ocr_action": "ocr_image",
                    "ocr_timeout": 5.0,
                    "to_text_scope": "all",
                    # 别在这里写回「只描写画面」的限制型提示词：那会把认人、认作品、
                    # 认梗的能力一起禁掉，视觉模型就只能报出「一个长发女孩」。
                    "to_text_prompt": DEFAULT_VISION_PROMPT,
                    "to_text_context": True,
                    "context_window": 6,
                    "to_text_timeout": 60,
                    # 思维链（<think>）也算在这个预算里：给 900 时，「把整张梗图的
                    # 文字照抄下来」这种长输出会被截断成不闭合的 JSON。
                    "to_text_max_tokens": 2000,
                    # QQ 原图常见 11~18MB，下载上限太小会直接「下载失败，无法识别」。
                    "max_download_bytes": 20971520,
                    # 端点多图层硬上限 10MiB，喂进去之前先压到下面这个规模。
                    "vision_max_side": 1600,
                    "vision_jpeg_quality": 85,
                    "vision_max_payload_bytes": 2000000,
                    "cache_ttl": 600,
                    "group_enabled": True,
                    "group_interval_seconds": 60,
                    "group_max_images": 4,
                    "vision": {
                        "enabled": True,
                        "provider_type": "openai_compatible",
                        "api_key": "",
                        "base_url": MINIMAX_OPENAI_BASE_URL,
                        "model": "MiniMax-M3",
                        "timeout": 60
                    }
                }
            },
            "memory": {
                "context_window_size": 50,
                "context_max_age_hours": 2.0,
                "enable_long_term_memory": True,
                "share_across_sessions": False,
                "db_path": "data/memory.db",
                "retrieval_top_k": 5,
                "half_life_days": 30,
                "similarity_weight": 0.85,
                "digest": {
                    "enabled": True,
                    "interval_messages": 20,
                    "min_messages": 10,
                    "max_tokens": 200
                },
                "group_analysis": {
                    "enabled": True,
                    "auto_enabled": True,
                    "auto_times": ["22:30-23:30"],
                    "min_messages": 10,
                    "max_messages": 500,
                    "max_prompt_chars": 24000,
                    "max_topics": 5,
                    "max_unhinged_quotes": 4,
                    "unhinged_min_score": 75,
                    "max_titles": 5,
                    # 日报 JSON 很长（5 话题 + 5 画像 + 4 逆天语录 + 锐评维度），
                    # 而 Responses 端点把 reasoning token 也计进输出上限。
                    # 1800 会在写到 unhinged_quotes 时被截断 → JSON 不闭合 →
                    # 逆天语录整块消失。实测完整输出约 2100~2200 token。
                    "max_tokens": 4000,
                    "max_report_chars": 3000,
                    "retention_days": 30,
                    "send_report": True,
                    "avatars_enabled": True,
                    "avatar_cache_days": 7,
                    "avatar_max_count": 12,
                    "avatar_timeout": 6
                },
                "slang": {
                    "enabled": True,
                    "interval_hours": 24,
                    "lookback_hours": 48,
                    "max_inject": 8,
                    "cleanup": {
                        "enabled": True,
                        "interval_hours": 24,
                        "lookback_hours": 168,
                        "max_entries": 40
                    }
                },
                "expression_learning": {
                    "enabled": True,
                    "interval_hours": 24,
                    "lookback_hours": 48,
                    "min_messages": 10,
                    "max_inject": 3
                },
                "profile": {
                    "enabled": True,
                    "interval_minutes": 30,
                    "min_facts": 2,
                    "daily_min_messages": 8,
                    "daily_window_days": 15,
                    "refresh_daily_count": 5,
                    "mbti_refresh_daily_count": 12,
                    "mbti_enabled": True,
                    "context_enabled": True,
                    "context_neighbors": 2,
                    "context_max_targets": 12
                }
            },
            # 消息新鲜度：掉线恢复后 NapCat 会一次性倒灌离线期间的消息，
            # 按消息自带时间戳丢弃，避免短时间内密集收发（QQ 风控高危行为）。
            "freshness": {
                "enabled": True,
                "group_max_age_seconds": 300,
                "directed_max_age_seconds": 1800,
                "private_max_age_seconds": 3600
            },
            "groups": {}
        }


def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
    """从群日报渲染文本里截两 marker 之间的段落。任一 marker 缺失返回空串。"""
    if not text or not start_marker or not end_marker:
        return ""
    start = text.find(start_marker)
    if start < 0:
        return ""
    end = text.find(end_marker, start + len(start_marker))
    if end < 0:
        return text[start:].strip()
    return text[start:end].strip()


async def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="爱丽丝 (Alice) - 群聊AI伙伴")
    parser.add_argument("-c", "--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--dashboard", action="store_true", help="Enable web dashboard")
    parser.add_argument("--dashboard-host", default="0.0.0.0", help="Dashboard host")
    parser.add_argument("--dashboard-port", type=int, default=30080, help="Dashboard port")
    args = parser.parse_args()

    # 信号处理
    loop = asyncio.get_event_loop()
    bot_instance = None

    def signal_handler():
        if bot_instance:
            asyncio.create_task(bot_instance.stop())

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)

    # 如果启用 Dashboard
    if args.dashboard:
        from dashboard import run_dashboard
        bot = GroupChatBot(config_path=args.config)
        bot_instance = bot

        # 初始化 Bot
        await bot.initialize()
        bot._running = True

        # 在线程中运行 Dashboard
        import threading

        def start_dashboard():
            run_dashboard(bot, host=args.dashboard_host, port=args.dashboard_port)

        dashboard_thread = threading.Thread(target=start_dashboard, daemon=True)
        dashboard_thread.start()
        logger.info(
            f"管理面板已启动：http://{args.dashboard_host}:{args.dashboard_port}"
        )

        # 在线程中连接 QQ 适配器
        async def connect_qq():
            # 清理循环（记忆衰减/画像提炼/状态清理）必须与消息处理跑在同一个
            # 事件循环上（即这个 QQ 线程），否则会跨线程访问同一批状态。
            # 注意 connect() 成功后会一直阻塞，清理任务要在它之前创建。
            cleanup_task = asyncio.create_task(bot._cleanup_loop())
            bot._tasks.append(cleanup_task)
            # token 用量的定时落库循环：同样必须与消息处理跑在同一个事件循环
            # （这个 QQ 线程），否则用量计数会跨线程读写。
            # 注意容器实际走的是 main() 这条路径，不经过 bot.run()，
            # 所以这个循环不能只写在 run() 里。
            usage_task = asyncio.create_task(bot._token_usage_loop())
            bot._tasks.append(usage_task)
            # 主模型降级时定期探活：降级期间只回 @/引用，等于不再调用主模型，
            # 必须自己探活，否则状态永远卡在降级。
            probe_task = asyncio.create_task(bot._health_probe_loop())
            bot._tasks.append(probe_task)
            # 表情包自动归类循环：同样必须与消息处理跑在同一个事件循环，
            # 否则它读写的素材状态会和消息线程打架。
            meme_task = asyncio.create_task(bot._meme_categorize_loop())
            bot._tasks.append(meme_task)
            try:
                await bot.qq_adapter.connect()
            except Exception as e:
                logger.warning(f"QQ 连接失败：{e}")
                # 连接失败也保持本线程的清理循环运行（测试模式）
                await asyncio.gather(cleanup_task, return_exceptions=True)

        qq_thread = threading.Thread(target=lambda: asyncio.run(connect_qq()), daemon=True)
        qq_thread.start()
        logger.info("QQ 适配器正在后台启动...")

        # 保持运行直到被中断
        try:
            while bot._running:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        finally:
            await bot.stop()
    else:
        # 仅运行 Bot
        bot = GroupChatBot(config_path=args.config)
        bot_instance = bot
        await bot.run()


if __name__ == "__main__":
    asyncio.run(main())
