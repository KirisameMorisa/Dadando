// ==UserScript==
// @name         Dadando - 本地AI助手
// @author       KK & Morisa
// @version      0.5.0
// @description  Dadando 的本地 AI 指令桥接与扩展入口，用于在海豹中注册并转发各类 AI 与规则查询指令
// @timestamp    2026-03-22
// @license      MIT
// ==/UserScript==

/*
  本脚本用于在海豹核心中注册 Dadando 的本地 AI 指令，
  并将请求转发到本地 FastAPI 服务。

  主要职责：
  1. 注册 AI 命令
  2. 检查访问权限与用户状态
  3. 控制冷却、并发请求和输入长度
  4. 将请求发送到本地 API
  5. 将后端返回结果回复到 QQ
*/

(() => {
  // =========================================================
  // 一、扩展基础信息
  // =========================================================

  const EXT_NAME = 'Dadando-local-ai-helper';
  const EXT_AUTHOR = 'KK & Morisa';
  const EXT_VERSION = '0.5.0';

  // 防止同名扩展重复加载
  if (seal.ext.find(EXT_NAME)) {
    console.log(`[${EXT_NAME}] already loaded, skip.`);
    return;
  }

  // =========================================================
  // 二、配置区
  // =========================================================

  const CONFIG = {
    // 本地 FastAPI 地址
    API_URL: 'http://127.0.0.1:8000/chat',

    // 群白名单；留空表示所有群都可用
    // 示例: 'QQ-Group:123456789'
    ALLOWED_GROUPS: [
      // 'QQ-Group:<your-group-id>',
    ],

    // 私聊白名单
    ALLOWED_PRIVATE_USERS: [
      // 'QQ:<your-qq-number>'
    ],

    // Master 用户列表（拥有最高权限的 QQ）
    MASTER_USERS: [
      // 'QQ:<your-qq-number>'
    ],

    // Master 详细错误开关
    DEFAULT_MASTER_VERBOSE_ERROR: false,  // 详细错误开关默认关闭
    MASTER_DEBUG_COMMAND_NAME: 'debug',   // 详细错误切换指令名称

    // 冷却配置（毫秒）
    SUCCESS_COOLDOWN_MS: 8000,            // 请求成功后的冷却时间
    FAIL_COOLDOWN_MS: 2000,               // 请求失败后的短冷却时间
    UNAUTHORIZED_COOLDOWN_MS: 60000,      // 未授权提示冷却时间

    // 请求与输出控制
    REQUEST_TIMEOUT_MS: 100000,            // API 请求超时时间

    // 延时思考提示
    SHOW_THINKING_MESSAGE: true,
    THINKING_MESSAGE_DELAY_MS: 5000,
    THINKING_MESSAGE_TEXT: '正在思考，请稍等……',

    // 未授权提示
    UNAUTHORIZED_MESSAGE: '未授权开启 AI 功能，请联系 Master 申请授权。'
  };

  /*
    命令定义表。
    新增命令时，优先在此处添加配置，再由 createCommand() 统一注册。
  */
  const COMMAND_DEFINITIONS = [
    {
      name: 'ask',
      mode: 'ask',
      help: '问 Dadando CoC 跑团相关的问题',
      usage: '问任何 CoC 跑团相关的问题，规则、怪物、技能、KP建议都行。示例：.ask 闪避怎么算？',
      maxInputLen: 400
    },
    {
      name: 'askrule',
      mode: 'askrule',
      help: '强制查规则（.ask 没识别出来时用）',
      usage: '如果 .ask 没帮你查规则，用这个强制查。示例：.askrule 孤注一掷',
      maxInputLen: 400
    },
    {
      name: 'npc',
      mode: 'npc',
      help: '生成一个 CoC 跑团用的 NPC',
      usage: '描述你想要的 NPC 特征。示例：.npc 1920年代上海，报社记者，女性',
      maxInputLen: 400
    },
    {
      name: 'scene',
      mode: 'scene',
      help: '生成一段 KP 可以直接读的场景描写',
      usage: '描述场景的要素。示例：.scene 雨夜码头，远处有雾',
      maxInputLen: 400
    },
    {
      name: 'sum',
      mode: 'sum',
      help: '总结跑团记录或长文本',
      usage: '把要总结的内容贴上来。示例：.sum 上一回我们调查了旧宅……',
      maxInputLen: 1000
    }
  ];

  // =========================================================
  // 三、运行期状态
  // =========================================================

  // key = userId, value = 下次允许请求的时间戳（毫秒）
  const userCooldownMap = new Map();

  // 当前正在处理中的用户集合
  const userInFlightSet = new Set();

  // Master 详细错误开关；未单独设置时回退到默认值
  const masterVerboseErrorMap = new Map();

  // =========================================================
  // 四、注册扩展
  // =========================================================

  const ext = seal.ext.new(EXT_NAME, EXT_AUTHOR, EXT_VERSION);
  seal.ext.register(ext);

  // =========================================================
  // 五、基础工具函数
  // =========================================================

  // 输出统一格式的日志
  function log(message) {
    console.log(`[${EXT_NAME}] ${message}`);
  }

  // 获取用户 ID，不存在时返回兜底值
  function getUserId(ctx) {
    return ctx && ctx.player && ctx.player.userId
      ? ctx.player.userId
      : 'unknown-user';
  }

  // 获取群 ID；非群消息时不作为群 ID 使用
  function getGroupId(ctx) {
    return ctx && ctx.group && ctx.group.groupId
      ? ctx.group.groupId
      : '';
  }

  // 判断当前会话是否为 QQ 群聊
  function isGroupChat(ctx) {
    const groupId = getGroupId(ctx);
    return /^QQ-Group:\d+$/.test(String(groupId));
  }

  // 提取 QQ 号码，用于群聊 @
  function extractQQNumber(userId) {
    const match = String(userId).match(/^QQ:(\d+)$/);
    return match ? match[1] : '';
  }

  // 构造群聊 @ 前缀
  function buildAtPrefix(ctx) {
    if (!isGroupChat(ctx)) {
      return '';
    }

    const qqNumber = extractQQNumber(getUserId(ctx));
    return qqNumber ? `[CQ:at,qq=${qqNumber}] ` : '';
  }

  // 统一回复入口；群聊时 @ 对方
  function reply(ctx, msg, text) {
    const finalText = `${buildAtPrefix(ctx)}${String(text || '')}`;
    seal.replyToSender(ctx, msg, finalText);
  }

  // 不带 @ 的回复入口；用于分段消息的后续段落
  function replyRaw(ctx, msg, text) {
    seal.replyToSender(ctx, msg, String(text || ''));
  }

  // 判断用户是否为 Master
  function isMasterUser(userId) {
    return CONFIG.MASTER_USERS.includes(userId);
  }

  // 读取 Master 详细错误开关
  function isMasterVerboseErrorEnabled(userId) {
    if (masterVerboseErrorMap.has(userId)) {
      return !!masterVerboseErrorMap.get(userId);
    }
    return !!CONFIG.DEFAULT_MASTER_VERBOSE_ERROR;
  }

  // 设置 Master 详细错误开关
  function setMasterVerboseError(userId, enabled) {
    masterVerboseErrorMap.set(userId, !!enabled);
  }

  // 检查访问权限
  function checkAccess(ctx, userId) {
    if (isMasterUser(userId)) {
      return { ok: true };
    }

    if (!isGroupChat(ctx)) {
      if (CONFIG.ALLOWED_PRIVATE_USERS.includes(userId)) {
        return { ok: true };
      }
      return { ok: false, reason: CONFIG.UNAUTHORIZED_MESSAGE };
    }

    const groupId = getGroupId(ctx);
    if (CONFIG.ALLOWED_GROUPS.length === 0) {
      return { ok: true };
    }

    if (!CONFIG.ALLOWED_GROUPS.includes(groupId)) {
      return { ok: false, reason: CONFIG.UNAUTHORIZED_MESSAGE };
    }

    return { ok: true };
  }

  // 读取冷却剩余时间（秒）；返回 0 表示当前不在冷却中
  function checkCooldown(userId) {
    const nextAllowedTime = userCooldownMap.get(userId) || 0;
    const remainMs = nextAllowedTime - Date.now();

    if (remainMs <= 0) {
      return 0;
    }

    return Math.ceil(remainMs / 1000);
  }

  // 写入冷却结束时间
  function markCooldown(userId, cooldownMs) {
    userCooldownMap.set(userId, Date.now() + cooldownMs);
  }

  // 检查用户是否已有请求正在处理中
  function isUserInFlight(userId) {
    return userInFlightSet.has(userId);
  }

  // 标记用户进入处理中状态
  function markInFlight(userId) {
    userInFlightSet.add(userId);
  }

  // 清理用户处理中状态
  function clearInFlight(userId) {
    userInFlightSet.delete(userId);
  }

  // 构造统一的帮助文本
  function buildCommandHelp(definition) {
    return `${definition.help}\n用法：.${definition.name} ${definition.usage}`;
  }

  // 为 Promise 增加超时保护
  function withTimeout(promise, timeoutMs) {
    return Promise.race([
      promise,
      new Promise((_, reject) => {
        setTimeout(() => {
          reject(new Error(`请求超时（>${timeoutMs / 1000} 秒）`));
        }, timeoutMs);
      })
    ]);
  }

  // 在调用后端后，若等待超过阈值发送“正在思考”
  function startDelayedThinkingNotice(ctx, msg, userId) {
    if (!CONFIG.SHOW_THINKING_MESSAGE) {
      return () => {};
    }

    let stopped = false;
    const timer = setTimeout(() => {
      if (!stopped && isUserInFlight(userId)) {
        reply(ctx, msg, CONFIG.THINKING_MESSAGE_TEXT);
      }
    }, CONFIG.THINKING_MESSAGE_DELAY_MS);

    return () => {
      if (!stopped) {
        stopped = true;
        clearTimeout(timer);
      }
    };
  }

  // =========================================================
  // 六、API 请求函数
  // =========================================================

  async function callApi(mode, text) {
    const payload = { mode, text };

    const response = await withTimeout(
      fetch(CONFIG.API_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
      }),
      CONFIG.REQUEST_TIMEOUT_MS
    );

    const rawText = await response.text();

    let data = null;
    try {
      data = JSON.parse(rawText);
    } catch (err) {
      data = null;
    }

    if (!response.ok) {
      const detail =
        (data && data.detail) ||
        rawText ||
        `HTTP ${response.status}`;

      throw new Error(`HTTP ${response.status}: ${detail}`);
    }

    if (!data || !data.ok) {
      const detail =
        (data && data.detail) ||
        rawText ||
        'API 返回格式异常或 ok=false';

      throw new Error(detail);
    }

    // 兼容新格式（reply 数组）和旧格式（answer 字符串）
    if (data.reply && Array.isArray(data.reply) && data.reply.length > 0) {
      return data.reply;
    }
    if (data.answer) {
      return [String(data.answer)];
    }
    return ['AI 没有返回内容。'];
  }

  // =========================================================
  // 七、命令构建
  // =========================================================

  function createCommand(definition) {
    const cmd = seal.ext.newCmdItemInfo();
    cmd.name = definition.name;
    cmd.help = buildCommandHelp(definition);

    cmd.solve = async (ctx, msg, cmdArgs) => {
      const userId = getUserId(ctx);
      const isMaster = isMasterUser(userId);
      const inputText = String(cmdArgs.getRestArgsFrom(1) || '').trim();

      // 1) 空输入检查
      if (!inputText) {
        reply(ctx, msg, `用法：.${definition.name} ${definition.usage}`);
        return seal.ext.newCmdExecuteResult(true);
      }

      // 2) 处理中检查（未授权场景同样生效，避免重复刷屏）
      if (!isMaster && isUserInFlight(userId)) {
        reply(ctx, msg, '你上一条 AI 请求还在处理中，请先等待返回。');
        return seal.ext.newCmdExecuteResult(true);
      }

      // 3) 冷却检查（未授权场景同样生效）
      if (!isMaster) {
        const remainSeconds = checkCooldown(userId);
        if (remainSeconds > 0) {
          reply(ctx, msg, `请求过于频繁，请 ${remainSeconds} 秒后再试。`);
          return seal.ext.newCmdExecuteResult(true);
        }
      }

      // 4) 访问权限检查
      const access = checkAccess(ctx, userId);
      if (!access.ok) {
        if (!isMaster) {
          markCooldown(userId, CONFIG.UNAUTHORIZED_COOLDOWN_MS);
        }
        reply(ctx, msg, access.reason);
        return seal.ext.newCmdExecuteResult(true);
      }

      // 5) 输入长度检查
      if (!isMaster && definition.maxInputLen && inputText.length > definition.maxInputLen) {
        reply(
          ctx,
          msg,
          `输入太长了，.${definition.name} 最多建议 ${definition.maxInputLen} 字，当前约 ${inputText.length} 字。`
        );
        return seal.ext.newCmdExecuteResult(true);
      }

      // 6) 标记当前请求进入处理中状态
      markInFlight(userId);
      const stopThinkingNotice = startDelayedThinkingNotice(ctx, msg, userId);

      try {
        const segments = await callApi(definition.mode, inputText);
        stopThinkingNotice();

        // 逐段发送，模拟打字节奏；只在第一段 @ 用户
        for (let i = 0; i < segments.length; i++) {
          if (i > 0) {
            await new Promise((resolve) => setTimeout(resolve, 500));
            replyRaw(ctx, msg, segments[i]);
          } else {
            reply(ctx, msg, segments[i]);
          }
        }

        if (!isMaster) {
          markCooldown(userId, CONFIG.SUCCESS_COOLDOWN_MS);
        }
      } catch (err) {
        stopThinkingNotice();

        const errorText = err && err.stack ? err.stack : String(err);
        log(`${definition.name} error: ${errorText}`);

        if (isMaster && isMasterVerboseErrorEnabled(userId)) {
          reply(ctx, msg, `AI 调用失败：${String(err.message || err)}`);
        } else {
          reply(ctx, msg, 'AI 服务暂时不可用，请稍后再试，或联系 Master 处理。');
        }

        if (!isMaster) {
          markCooldown(userId, CONFIG.FAIL_COOLDOWN_MS);
        }
      } finally {
        stopThinkingNotice();
        clearInFlight(userId);
      }

      return seal.ext.newCmdExecuteResult(true);
    };

    return cmd;
  }

  // Master 详细错误开关命令
  function createMasterDebugCommand() {
    const cmd = seal.ext.newCmdItemInfo();
    cmd.name = CONFIG.MASTER_DEBUG_COMMAND_NAME;
    cmd.help = `切换 Master 详细错误提示\n用法：.${CONFIG.MASTER_DEBUG_COMMAND_NAME} on / off / status`;

    cmd.solve = (ctx, msg, cmdArgs) => {
      const userId = getUserId(ctx);
      const isMaster = isMasterUser(userId);
      const action = String(cmdArgs.getRestArgsFrom(1) || '').trim().toLowerCase();

      if (!isMaster) {
        reply(ctx, msg, '该指令仅 Master 可用。');
        return seal.ext.newCmdExecuteResult(true);
      }

      if (action === 'on') {
        setMasterVerboseError(userId, true);
        reply(ctx, msg, 'Master 详细错误提示已开启。');
        return seal.ext.newCmdExecuteResult(true);
      }

      if (action === 'off') {
        setMasterVerboseError(userId, false);
        reply(ctx, msg, 'Master 详细错误提示已关闭。');
        return seal.ext.newCmdExecuteResult(true);
      }

      if (action === 'status') {
        reply(
          ctx,
          msg,
          `Master 详细错误提示当前为：${isMasterVerboseErrorEnabled(userId) ? 'on' : 'off'}`
        );
        return seal.ext.newCmdExecuteResult(true);
      }

      reply(ctx, msg, `用法：.${CONFIG.MASTER_DEBUG_COMMAND_NAME} on / off / status`);
      return seal.ext.newCmdExecuteResult(true);
    };

    return cmd;
  }

  // =========================================================
  // 八、注册命令
  // =========================================================

  function registerCommands() {
    COMMAND_DEFINITIONS.forEach((definition) => {
      ext.cmdMap[definition.name] = createCommand(definition);
    });

    ext.cmdMap[CONFIG.MASTER_DEBUG_COMMAND_NAME] = createMasterDebugCommand();
  }

  // =========================================================
  // 九、初始化
  // =========================================================

  registerCommands();
  log(`loaded v${EXT_VERSION}`);
})();