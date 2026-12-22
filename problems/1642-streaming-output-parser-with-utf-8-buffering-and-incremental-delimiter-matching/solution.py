class StreamParser:
    """
    流式解析器，把后端按字节块推送的 token 流解析成事件列表。

    三个 phase 的流转：
        reasoning --(遇到 think_end)--> text --(遇到 tool_open)--> tool
        tool --(遇到 tool_close)--> text

    delimiter 本身会被消费掉，不会出现在输出里。
    """

    def __init__(self, think_end="</think>", tool_open="<tool>", tool_close="</tool>"):
        # ---- 可配置的 delimiter ----
        self.think_end = think_end
        self.tool_open = tool_open
        self.tool_close = tool_close

        # ---- 解析状态 ----
        # 当前 phase：'reasoning' / 'text' / 'tool'
        self.phase = "reasoning"

        # 当前 delimiter 已匹配的字符数（即 self._held 的长度）
        self._j = 0

        # 正在“悬而未决”的候选匹配字符串。
        # 不变量：len(self._held) == self._j
        # 它是当前 phase 的 delimiter 的前缀，可能成为 delimiter，也可能被回退输出。
        self._held = ""

        # UTF-8 尾部不完整字节，留到下一次 feed() 再拼
        self._utf8_tail = b""

        # tool 阶段累积的内容，直到 tool_close 完成才一次性输出
        self._tool_content = ""

        # ---- 预计算三个 delimiter 的 KMP 失败表 ----
        # 失败表 fail[i] = delimiter[0..i] 的最长真前缀 = 最长真后缀的长度
        self._fail_think = self._build_fail(think_end)
        self._fail_tool_open = self._build_fail(tool_open)
        self._fail_tool_close = self._build_fail(tool_close)

    # ------------------------------------------------------------------
    # KMP 失败表
    # ------------------------------------------------------------------
    @staticmethod
    def _build_fail(p):
        """
        构建 KMP 失败表（prefix function）。
        fail[i] 表示：模式串 p 的前 i+1 个字符组成的子串，
        它的最长“真前缀同时也是真后缀”的长度。

        失配时用它把 j 直接跳到 fail[j-1]，无需回退已读字符。
        """
        if not p:
            return []
        pi = [0] * len(p)
        for i in range(1, len(p)):
            j = pi[i - 1]
            # 若 p[i] != p[j]，沿 fail 链回退，直到匹配或 j==0
            while j > 0 and p[i] != p[j]:
                j = pi[j - 1]
            # 若匹配，前缀长度 +1
            if p[i] == p[j]:
                j += 1
            pi[i] = j
        return pi

    # ------------------------------------------------------------------
    # 增量 UTF-8 解码
    # ------------------------------------------------------------------
    def _decode_complete(self, chunk):
        """
        只解码完整的 UTF-8 字符。
        根据 lead byte 判断本字符需要几个字节：
            0b0xxxxxxx -> 1 字节
            0b110xxxxx -> 2 字节
            0b1110xxxx -> 3 字节
            0b11110xxx -> 4 字节
        如果 chunk 末尾某个字符的字节数不够，把剩余字节存进 self._utf8_tail，
        等下一次 feed() 再拼起来解码。
        返回本次可以确定的所有完整字符组成的字符串。
        """
        data = self._utf8_tail + chunk
        out = []
        i = 0
        n = len(data)

        while i < n:
            b = data[i]
            # 根据 lead byte 决定该字符占多少字节
            if b < 0x80:
                length = 1
            elif 0xC0 <= b <= 0xDF:
                length = 2
            elif 0xE0 <= b <= 0xEF:
                length = 3
            elif 0xF0 <= b <= 0xF7:
                length = 4
            else:
                # 非法 lead byte，按单字节处理（容错）
                length = 1

            # 字节不够 -> 留给下一次
            if i + length > n:
                self._utf8_tail = data[i:]
                return "".join(out)

            # 完整解码这一个字符
            try:
                out.append(data[i:i + length].decode("utf-8"))
            except UnicodeDecodeError:
                # 容错：非法字节序列用替换符
                out.append(data[i:i + length].decode("utf-8", errors="replace"))
            i += length

        # 全部消费完，清空尾部
        self._utf8_tail = b""
        return "".join(out)

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def _current_delimiter(self):
        """
        返回当前 phase 需要匹配的 (delimiter 字符串, KMP 失败表)。
        phase 决定了要匹配哪个 delimiter。
        """
        if self.phase == "reasoning":
            return self.think_end, self._fail_think
        if self.phase == "text":
            return self.tool_open, self._fail_tool_open
        return self.tool_close, self._fail_tool_close

    @staticmethod
    def _append_event(events, kind, text):
        """
        向事件列表追加一个事件。
        若最后一个事件 kind 相同，则合并到该事件里（要求：在一次 feed() 内合并）。
        """
        if events and events[-1][0] == kind:
            events[-1] = (kind, events[-1][1] + text)
        else:
            events.append((kind, text))

    def _emit_content(self, text, events):
        """
        输出“已确认是内容”的文本。
        - 非 tool phase：直接输出到 events（按当前 phase 作为 kind）
        - tool phase：累积到 self._tool_content，不立即输出
          因为要求 tool 内容在 tool_close 完成时作为单个事件输出
        """
        if not text:
            return
        if self.phase == "tool":
            self._tool_content += text
        else:
            self._append_event(events, self.phase, text)

    def _finish_delimiter(self, events):
        """
        当前 phase 的 delimiter 完整匹配到了。
        消费掉 delimiter，按状态转移表切换 phase。
        """
        if self.phase == "reasoning":
            # reasoning 结束，进入 text
            self.phase = "text"
        elif self.phase == "text":
            # text 中遇到 tool_open，进入 tool
            self.phase = "tool"
            self._tool_content = ""
        else:  # tool
            # tool 结束，把累积的 tool 内容作为一个事件输出
            content = self._tool_content
            self._tool_content = ""
            self.phase = "text"
            self._append_event(events, "tool", content)

        # 无论哪种切换，delimiter 已经消费掉，匹配状态清零
        self._j = 0
        self._held = ""

    # ------------------------------------------------------------------
    # 核心：单字符处理
    # ------------------------------------------------------------------
    def _process_char(self, ch, events):
        """
        把单个已解码字符喂给 KMP，处理三种情况：
          (1) 失配 + 回退：held 中掉出匹配窗口的前缀立即输出
          (2) 匹配上 delimiter 下一个字符：加入 held，若完整命中则切换 phase
          (3) j==0 且不匹配 delimiter 首字符：直接作为内容输出
        """
        delim, fail = self._current_delimiter()
        j = self._j
        held = self._held

        # ---- 失配回退 ----
        # 沿 fail 链回退：held 的前 (j - new_j) 个字符不再可能是 delimiter 前缀，
        # 它们已经被确认是普通内容，立即输出。
        while j > 0 and ch != delim[j]:
            new_j = fail[j - 1]
            drop = j - new_j
            if drop:
                self._emit_content(held[:drop], events)
                held = held[drop:]
            j = new_j

        # ---- 尝试匹配下一个字符 ----
        if j < len(delim) and ch == delim[j]:
            held += ch
            j += 1

            # 完整匹配到 delimiter
            if j == len(delim):
                self._finish_delimiter(events)
                return

            # 还没匹配完，更新状态，等待下一个字符
            self._j = j
            self._held = held
        else:
            # j==0 且 ch 不是 delimiter 的首字符：直接输出为内容
            self._emit_content(ch, events)
            self._j = 0
            self._held = ""

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def feed(self, chunk):
        """
        消费一个 bytes 块，返回本次调用产生的事件列表。

        处理流程：
          1) 增量 UTF-8 解码，只解出完整字符
          2) 逐字符喂给 KMP 状态机
          3) events 里相邻的同 kind 事件已经合并
        """
        events = []
        text = self._decode_complete(chunk)
        for ch in text:
            self._process_char(ch, events)
        return events

    def finish(self):
        """
        流结束时调用。
        - 把 held 内容作为当前 phase 的内容输出
        - tool 阶段把未闭合的 tool 内容也输出
        - 丢弃不完整 UTF-8 字节和匹配状态
        返回本次产生的事件列表。
        """
        events = []

        if self.phase == "tool":
            # tool 阶段：累积内容 + held（held 可能是 tool_close 的前缀）
            # 都作为 tool 内容输出
            content = self._tool_content + self._held
            if content:
                self._append_event(events, "tool", content)
        else:
            # 非 tool 阶段：held 作为当前 phase 的内容输出
            if self._held:
                self._append_event(events, self.phase, self._held)

        # 清理状态
        self._utf8_tail = b""       # 丢弃不完整 UTF-8 字节
        self._held = ""
        self._j = 0
        self._tool_content = ""

        return events