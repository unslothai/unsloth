# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Chat template of the released tokenizer (v15), as our GGUF files carry it."""

CHAT_TEMPLATE = r"""{#- Mirrors mistral_common (tokenizer v15) InstructTokenizerV15 + InstructRequestNormalizerV15 -#}
{%- macro content(message, state, strip=false) -%}
    {%- set state.sep = '\n\n' if state.text else '' -%}
    {%- if message.content is string and message.content -%}
        {%- set c = message.content -%}
        {%- if message.role in ['user', 'tool'] and '<__media_' in c -%}
            {#- upstream llama.cpp server: media markers inside a string, no separator before an image -#}
            {%- if state.img_first and c.endswith('__>') -%}
                {#- the moved image was emitted after [INST]; slicing keeps llama.cpp's media mark on the marker -#}
                {%- set c = c[:(c.split('<__media_')[0] | length)] -%}
            {%- endif -%}
            {%- if c.startswith('<__media_') -%}
                {%- set state.sep = '' -%}
            {%- endif -%}
            {%- if c -%}
                {{- state.sep + c -}}
                {%- set state.text = not c.endswith('__>') -%}
            {%- endif -%}
        {%- else -%}
            {{- state.sep + (c.rstrip(' ') if strip else c) -}}
            {%- set state.text = true -%}
        {%- endif -%}
    {%- elif message.content -%}
        {%- set last = namespace(idx=-1) -%}
        {%- if strip -%}
            {%- for part in message.content if part.type == 'text' and part.text -%}
                {%- set last.idx = loop.index0 -%}
            {%- endfor -%}
        {%- endif -%}
        {%- set texts = namespace(idx=0) -%}
        {%- for part in message.content -%}
            {%- if part.type == 'text' -%}
                {%- if part.text -%}
                    {{- state.sep + (part.text.rstrip(' ') if texts.idx == last.idx else part.text) -}}
                    {%- set texts.idx = texts.idx + 1 -%}
                    {%- set state.sep = '' -%}
                    {%- set state.text = true -%}
                {%- endif -%}
            {%- elif part.type in ['image', 'image_url', 'media_marker'] and message.role in ['user', 'tool'] -%}
                {#- the user turn's single trailing image is moved to the front of the turn, like mistral_common -#}
                {%- if not state.img_first -%}
                    {{- part.text if part.type == 'media_marker' else '[IMG]' -}}
                    {%- set state.sep = '' -%}
                    {%- set state.text = false -%}
                {%- endif -%}
            {%- elif part.type == 'thinking' and message.role == 'assistant' -%}
                {{- '[THINK]' + part.thinking -}}
                {%- set state.sep = '' -%}
                {%- set state.text = false -%}
                {%- if part.closed is not defined or part.closed -%}
                    {{- '[/THINK]' -}}
                {%- endif -%}
            {%- else -%}
                {{- raise_exception('Unsupported content for ' + message.role) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{{- bos_token -}}
{%- set ns = namespace(first_user=true, calls=[], results=[], text=false, img_first=false, strip_idx=-1) -%}
{%- for message in messages -%}
    {%- set idx = loop.index0 -%}
    {%- set first = loop.first or messages[loop.index0 - 1].role != message.role -%}
    {%- set last = loop.last or messages[loop.index].role != message.role -%}
    {%- if first or message.role == 'system' -%}
        {%- set ns.text = false -%}
    {%- endif -%}
    {%- if first and message.role in ['user', 'assistant'] -%}
        {#- scan the run of consecutive messages with this role -#}
        {%- set run = namespace(open=true, n_img=0, n_text=0, last_img=false, img='', think=false, strip_idx=-1) -%}
        {%- for m in messages[idx:] -%}
            {%- set mi = idx + loop.index0 -%}
            {%- if m.role != message.role -%}
                {%- set run.open = false -%}
            {%- endif -%}
            {%- if run.open -%}
                {%- if m.reasoning_content or m.reasoning -%}
                    {%- set run.think = true -%}
                {%- endif -%}
                {%- if m.content is string -%}
                    {%- set pieces = m.content.split('<__media_') if m.role == 'user' else [m.content] -%}
                    {%- if pieces[0] or (pieces | length > 1 and not m.content.endswith('__>')) -%}
                        {%- set run.n_text = run.n_text + 1 -%}
                        {%- set run.strip_idx = mi -%}
                    {%- endif -%}
                    {%- if pieces | length > 1 -%}
                        {%- set run.n_img = run.n_img + pieces | length - 1 -%}
                        {%- set run.img = m.content[(m.content | length) - (pieces[-1] | length) - 9:] -%}
                        {%- set run.last_img = m.content.endswith('__>') -%}
                    {%- elif m.content -%}
                        {%- set run.last_img = false -%}
                    {%- endif -%}
                {%- elif m.content -%}
                    {%- for part in m.content -%}
                        {%- if part.type == 'text' and part.text -%}
                            {%- set run.n_text = run.n_text + 1 -%}
                            {%- set run.last_img = false -%}
                            {%- set run.strip_idx = mi -%}
                        {%- elif part.type in ['image', 'image_url', 'media_marker'] -%}
                            {%- set run.n_img = run.n_img + 1 -%}
                            {%- set run.last_img = true -%}
                            {%- set run.img = part.text if part.type == 'media_marker' else '[IMG]' -%}
                        {%- elif part.type == 'thinking' -%}
                            {%- set run.think = true -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
        {%- set ns.img_first = message.role == 'user' and run.n_img == 1 and run.last_img and run.n_text > 0 -%}
        {%- set ns.img = run.img -%}
        {#- a pure-text assistant turn has its trailing spaces stripped -#}
        {%- set ns.strip_idx = run.strip_idx if message.role == 'assistant' and not run.think else -1 -%}
    {%- endif -%}
    {%- if message.role == 'system' -%}
        {{- '[SYSTEM_PROMPT]' + content(message, ns) + '[/SYSTEM_PROMPT]' -}}
    {%- elif message.role == 'user' -%}
        {%- if ns.first_user -%}
            {%- set ns.first_user = false -%}
            {%- if tools -%}
                {{- '[AVAILABLE_TOOLS][' -}}
                {%- for tool in tools -%}
                    {%- set fn = tool.function -%}
                    {%- set spec = {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}} -%}
                    {{- {'type': 'function', 'function': spec} | tojson -}}
                    {%- if not loop.last %}{{ ', ' }}{% endif -%}
                {%- endfor -%}
                {{- '][/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {%- set effort = reasoning_effort | default('high', true) -%}
            {%- if effort not in ['low', 'high', 'max'] -%}
                {{- raise_exception('reasoning_effort must be low, high or max') -}}
            {%- endif -%}
            {%- set settings = {'reasoning_effort': effort} -%}
            {%- set schema = json_schema if json_schema is defined else none -%}
            {%- if schema is none and response_format is defined and response_format is not none -%}
                {%- if response_format.type == 'json_schema' -%}
                    {%- set schema = (response_format.json_schema or {}).schema -%}
                {%- elif response_format.type == 'json_object' -%}
                    {%- set schema = {'anyOf': [{'type': 'object'}, {'type': 'array'}]} -%}
                {%- endif -%}
            {%- endif -%}
            {%- if schema is not none -%}
                {%- set settings = {'json_schema': schema, 'reasoning_effort': effort} -%}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}
        {%- endif -%}
        {%- if first %}{{ '[INST]' + (ns.img if ns.img_first else '') }}{% endif -%}
        {{- content(message, ns) -}}
        {%- if last %}{{ '[/INST]' }}{% endif -%}
    {%- elif message.role == 'assistant' -%}
        {%- set reasoning = message.reasoning_content or message.reasoning -%}
        {%- if reasoning -%}
            {{- '[THINK]' + reasoning + '[/THINK]' -}}
            {%- set ns.text = false -%}
        {%- endif -%}
        {{- content(message, ns, idx == ns.strip_idx) -}}
        {%- if first %}{% set ns.calls = [] %}{% endif -%}
        {%- set ns.calls = ns.calls + (message.tool_calls or []) -%}
        {%- if last -%}
            {%- for call in ns.calls -%}
                {%- set args = call.function.arguments or {} -%}
                {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' -}}
                {{- args if args is string else args | tojson -}}
            {%- endfor -%}
            {%- if not message.prefix %}{{ eos_token }}{% endif -%}
        {%- endif -%}
    {%- elif message.role == 'tool' -%}
        {%- set ns.results = ns.results + [message] -%}
        {%- if last -%}
            {%- set ids = ns.calls | map(attribute='id') | list -%}
            {%- for id in ids if id -%}
                {%- for result in ns.results if result.tool_call_id == id -%}
                    {{- '[TOOL_RESULTS]' + content(result, namespace(text=false, img_first=false)) + '[/TOOL_RESULTS]' -}}
                {%- endfor -%}
            {%- endfor -%}
            {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ids -%}
                {{- '[TOOL_RESULTS]' + content(result, namespace(text=false, img_first=false)) + '[/TOOL_RESULTS]' -}}
            {%- endfor -%}
            {%- set ns.results = [] -%}
            {%- set ns.calls = [] -%}
        {%- endif -%}
    {%- else -%}
        {{- raise_exception('Unsupported role: ' + message.role) -}}
    {%- endif -%}
{%- endfor -%}
"""
