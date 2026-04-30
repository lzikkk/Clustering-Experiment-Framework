# -*- coding: utf-8 -*-
"""
企业微信通知模块

基于企业微信群机器人 Webhook 机制，在实验完成/失败时发送通知消息。
配置通过 main_gui.py 的「配置编辑」Tab 或直接编辑 config.py 设置。

使用方式:
    1. 在企业微信群中添加群机器人，获取 Webhook URL
    2. 在 config.py 中设置 WECOM_WEBHOOK_URL
    3. 在 GUI 中勾选「启用企业微信通知」并配置触发条件
"""

import json
import time
import urllib.request
import urllib.error
import traceback


def _send_text(webhook_url, content, mentioned_list=None):
    data = {
        "msgtype": "text",
        "text": {
            "content": content,
            "mentioned_list": mentioned_list or [],
        },
    }
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _send_markdown(webhook_url, content):
    data = {
        "msgtype": "markdown",
        "markdown": {"content": content},
    }
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


class WeComNotifier:
    """
    企业微信通知器

    参数:
        webhook_url: 企业微信机器人 Webhook 地址
        enable: 是否启用通知
        notify_on_start: 实验开始时通知
        notify_on_done: 每完成一个任务时通知 (频繁时建议关闭)
        notify_on_fail: 任务失败时通知
        notify_on_finish: 实验全部完成时通知
        mention_all: 完成时 @所有人
    """

    def __init__(
        self,
        webhook_url="",
        enable=False,
        notify_on_start=True,
        notify_on_done=False,
        notify_on_fail=True,
        notify_on_finish=True,
        mention_all=False,
    ):
        self.webhook_url = webhook_url
        self.enable = enable
        self.notify_on_start = notify_on_start
        self.notify_on_done = notify_on_done
        self.notify_on_fail = notify_on_fail
        self.notify_on_finish = notify_on_finish
        self.mention_all = mention_all
        self._failures = []
        self._success_count = 0
        self._total_count = 0

    @property
    def available(self):
        return bool(self.webhook_url) and self.enable

    def reset(self, total=0):
        self._failures = []
        self._success_count = 0
        self._total_count = total

    def _resolve_url(self):
        url = self.webhook_url.strip()
        if not url:
            return ""
        if url.startswith("https://"):
            return url
        if url.startswith("http://"):
            return url
        return f"https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key={url}"

    def _send(self, msg_type="text", content="", mentioned=None):
        url = self._resolve_url()
        if not url:
            return
        if not self.available:
            return
        try:
            if msg_type == "markdown":
                _send_markdown(url, content)
            else:
                _send_text(url, content, mentioned or [])
        except Exception as e:
            print(f"[WeCom] 通知发送失败: {e}")

    def on_start(self, methods, datasets, data_class, timestamp):
        self.reset(total=len(methods) * len(datasets))
        if not self.notify_on_start:
            return
        content = (
            f"🚀 聚类实验已启动\n"
            f"时间戳: {timestamp}\n"
            f"算法: {', '.join(methods[:6])}{'...' if len(methods)>6 else ''} ({len(methods)}种)\n"
            f"数据集: {', '.join(datasets[:5])}{'...' if len(datasets)>5 else ''} ({len(datasets)}个, {data_class})\n"
            f"总任务数: {self._total_count}"
        )
        self._send("text", content)

    def on_task_done(self, method, dataset):
        self._success_count += 1
        if not self.notify_on_done:
            return

    def on_task_fail(self, method, dataset, error):
        self._failures.append((method, dataset, error))
        if not self.notify_on_fail:
            return
        short_error = error[:120] + "..." if len(str(error)) > 120 else error
        content = f"⚠️ 任务失败\n算法: {method}\n数据集: {dataset}\n错误: {short_error}"
        self._send("text", content)

    def on_finish(self, elapsed_seconds, stopped=False):
        if not self.notify_on_finish:
            return
        prefix = "⏹ 已停止" if stopped else "✅ 全部完成"
        mentioned = ["@all"] if self.mention_all else []

        fail_lines = ""
        if self._failures:
            fail_lines = "\n失败列表:\n" + "\n".join(
                f"- {m} / {d}: {e[:60]}" for m, d, e in self._failures[:5]
            )
            if len(self._failures) > 5:
                fail_lines += f"\n... 还有 {len(self._failures)-5} 个"

        content = (
            f"{prefix}\n"
            f"进度: {self._success_count}/{self._total_count}\n"
            f"耗时: {elapsed_seconds:.1f}s\n"
            f"成功: {self._success_count - len(self._failures)} | 失败: {len(self._failures)}"
            f"{fail_lines}"
        )
        self._send("text", content, mentioned)
