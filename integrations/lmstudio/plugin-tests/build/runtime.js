"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.RuntimeClient = void 0;
const limit = 1024 * 1024;
function object(value) {
    if (value === null || typeof value !== 'object' || Array.isArray(value))
        throw new Error('Invalid gateway object');
    return value;
}
function baseUrl(input) {
    const u = new URL(input);
    if (u.protocol !== 'http:' || u.hostname !== '127.0.0.1' || u.username || u.password || u.search || u.hash || !/^\/?$/.test(u.pathname))
        throw new Error('Use a loopback gateway URL such as http://127.0.0.1:8001 (no /v1)');
    return u.origin;
}
class RuntimeClient {
    base;
    constructor(url) { this.base = baseUrl(url); }
    async request(path, signal, body) {
        signal.throwIfAborted();
        const response = await fetch(this.base + path, { signal, redirect: 'error', ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });
        if (!response.ok) {
            await response.body?.cancel();
            throw new Error(`Colibri gateway ${response.status} at ${path}`);
        }
        return response;
    }
    async models(signal) {
        const result = object(await (await this.request('/v1/models', signal)).json());
        if (!Array.isArray(result.data))
            throw new Error('Invalid model catalogue');
        const ids = result.data.map(m => object(m).id);
        if (ids.some(x => typeof x !== 'string' || !x) || new Set(ids).size !== ids.length)
            throw new Error('Invalid or duplicate model IDs');
        return ids;
    }
    async status(signal) { return object(await (await this.request('/health', signal)).json()); }
    async load(model, signal) { return object(await (await this.request('/runtime/load', signal, { model })).json()); }
    async unload(signal) { return object(await (await this.request('/runtime/unload', signal, {})).json()); }
    async generate(options, messages, tools, output, signal) {
        const { model, temperature, top_p, max_tokens } = options;
        if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2 || !Number.isFinite(top_p) || top_p <= 0 || top_p > 1 || !Number.isSafeInteger(max_tokens) || max_tokens < 1)
            throw new Error('Invalid generation parameters');
        const ids = await this.models(signal);
        const selected = model.trim() || (ids.length === 1 ? ids[0] : '');
        if (!selected || !ids.includes(selected))
            throw new Error('Select an exact configured Colibri model ID. Available: ' + ids.join(', '));
        const r = await this.request('/v1/chat/completions', signal, { model: selected, temperature, top_p, max_tokens, messages, ...(tools.length ? { tools } : {}), stream: true });
        if (!r.headers.get('Content-Type')?.toLowerCase().includes('text/event-stream') || !r.body) {
            await r.body?.cancel();
            throw new Error('Expected SSE response');
        }
        const reader = r.body.getReader();
        const decoder = new TextDecoder('utf-8', { fatal: true });
        let lineBuffer = '', data = [], eventSize = 0, done = false, finish;
        const calls = new Map();
        function onEvent() {
            if (!data.length)
                return;
            const value = data.join('\n');
            data = [];
            eventSize = 0;
            if (done)
                throw new Error('Data after terminal SSE marker');
            if (value === '[DONE]') {
                done = true;
                return;
            }
            const chunk = object(JSON.parse(value));
            if (chunk.error)
                throw new Error('Inference returned an error event');
            if (!Array.isArray(chunk.choices))
                throw new Error('Invalid SSE choices');
            if (chunk.choices.length === 0)
                return; // usage-only chunk
            if (chunk.choices.length !== 1)
                throw new Error('Multiple choices not supported');
            const choice = object(chunk.choices[0]);
            if (choice.index !== undefined && choice.index !== 0)
                throw new Error('Unexpected choice index');
            if (finish !== undefined)
                throw new Error('Choice after finish');
            const delta = choice.delta === undefined || choice.delta === null ? {} : object(choice.delta);
            if (typeof delta.reasoning_content === 'string' && delta.reasoning_content)
                output.reasoning(delta.reasoning_content);
            if (typeof delta.content === 'string' && delta.content)
                output.text(delta.content);
            if (delta.tool_calls !== undefined && delta.tool_calls !== null) {
                if (!Array.isArray(delta.tool_calls))
                    throw new Error('Invalid tool calls');
                for (const item of delta.tool_calls) {
                    const tc = object(item), index = tc.index;
                    if (typeof index !== 'number' || !Number.isInteger(index) || index < 0 || index >= 64)
                        throw new Error('Invalid tool index');
                    const entry = calls.get(index) || { id: '', name: '', args: '' };
                    if (typeof tc.id === 'string') {
                        if (entry.id && entry.id !== tc.id)
                            throw new Error('Conflicting tool ID');
                        entry.id = tc.id;
                    }
                    const fn = tc.function === undefined ? {} : object(tc.function);
                    if (typeof fn.name === 'string')
                        entry.name += fn.name;
                    if (typeof fn.arguments === 'string')
                        entry.args += fn.arguments;
                    if (entry.id.length + entry.name.length + entry.args.length > limit)
                        throw new Error('Tool call too large');
                    calls.set(index, entry);
                }
            }
            if (choice.finish_reason !== undefined && choice.finish_reason !== null) {
                if (typeof choice.finish_reason !== 'string')
                    throw new Error('Invalid finish reason');
                finish = choice.finish_reason;
            }
        }
        function onLine(line) {
            if (line.endsWith('\r'))
                line = line.slice(0, -1);
            if (line === '') {
                onEvent();
                return;
            }
            if (line.startsWith('data:')) {
                const part = line.slice(5).replace(/^ /, '');
                eventSize += part.length + 1;
                if (eventSize > limit)
                    throw new Error('SSE event too large');
                data.push(part);
            }
            else if (line === 'data') {
                if (++eventSize > limit)
                    throw new Error('SSE event too large');
                data.push('');
            }
        }
        function consume(text) {
            lineBuffer += text;
            let cut;
            while ((cut = lineBuffer.indexOf('\n')) >= 0) {
                if (cut > limit)
                    throw new Error('SSE line too large');
                onLine(lineBuffer.slice(0, cut));
                lineBuffer = lineBuffer.slice(cut + 1);
            }
            if (lineBuffer.length > limit)
                throw new Error('SSE line too large');
        }
        try {
            for (;;) {
                signal.throwIfAborted();
                const part = await reader.read();
                if (part.done)
                    break;
                consume(decoder.decode(part.value, { stream: true }));
            }
            consume(decoder.decode());
            signal.throwIfAborted();
            if (lineBuffer || data.length || !done || finish === undefined)
                throw new Error('Incomplete SSE completion');
            if (!['stop', 'length', 'tool_calls'].includes(finish))
                throw new Error('Unsupported finish reason: ' + finish);
            if (calls.size && finish !== 'tool_calls' || finish === 'tool_calls' && !calls.size)
                throw new Error('Incomplete tool call completion');
            // Validate every call before releasing any call for execution; do not replay.
            const validated = [...calls].sort((a, b) => a[0] - b[0]).map(([, v]) => {
                if (!v.id || !v.name)
                    throw new Error('Incomplete tool call');
                return { id: v.id, name: v.name, arguments: object(JSON.parse(v.args)) };
            });
            const allowedNames = new Set(tools.map(t => object(t.function).name));
            if (new Set(validated.map(x => x.id)).size !== validated.length || validated.some(x => !allowedNames.has(x.name)))
                throw new Error('Invalid or undeclared tool call');
            for (const call of validated) {
                signal.throwIfAborted();
                output.tool(call);
            }
        }
        finally {
            try {
                await reader.cancel();
            }
            catch { /* already aborted or closed */ }
            reader.releaseLock();
        }
    }
}
exports.RuntimeClient = RuntimeClient;
