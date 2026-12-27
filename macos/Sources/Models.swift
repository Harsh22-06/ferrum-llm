import Foundation

struct LocalModel: Identifiable, Hashable {
    var id: String { path }
    let name: String
    let path: String
    let sizeBytes: Int64
    let hasVision: Bool

    init(name: String, path: String, sizeBytes: Int64, hasVision: Bool = false) {
        self.name = name
        self.path = path
        self.sizeBytes = sizeBytes
        self.hasVision = hasVision
    }

    var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: sizeBytes, countStyle: .file)
    }

    var shortName: String {
        name.replacingOccurrences(of: ".gguf", with: "")
    }

    var supportsThinking: Bool {
        let lower = name.lowercased()
        return lower.contains("qwen3") || lower.contains("qwq") || lower.contains("deepseek-r1")
    }

    var isCodeModel: Bool {
        let lower = name.lowercased()
        return lower.contains("coder") || lower.contains("codellama") || lower.contains("starcoder")
    }
}

enum TokenOrigin: String, Codable {
    case prefill
    case standard
    case draftAccepted = "draft_accepted"
    case targetCorrection = "target_correction"
    case bonus
}

struct TokenSpan: Identifiable, Equatable, Codable {
    let id: UUID
    let text: String
    let origin: TokenOrigin
    let step: Int
    let stepEmitted: Int
    let stepDrafted: Int

    init(
        id: UUID = UUID(),
        text: String,
        origin: TokenOrigin,
        step: Int,
        stepEmitted: Int,
        stepDrafted: Int
    ) {
        self.id = id
        self.text = text
        self.origin = origin
        self.step = step
        self.stepEmitted = stepEmitted
        self.stepDrafted = stepDrafted
    }
}

struct AttachedFile: Identifiable, Equatable {
    let id = UUID()
    let name: String
    let content: String

    var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: Int64(content.utf8.count), countStyle: .file)
    }
}

struct Telemetry: Codable, Equatable {
    let promptTokens: Int
    let prefixCacheHit: Int
    let generatedTokens: Int
    let prefillMs: Double
    let decodeMs: Double
    let prefillTokPerSec: Double
    let decodeTokPerSec: Double
    let decodeForwardPasses: Int
    let totalForwardPasses: Int
    let draftsProposed: Int
    let draftTokensProposed: Int
    let draftTokensAccepted: Int
    let acceptanceRatePct: Double
    let meanTokensPerStep: Double

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case prefixCacheHit = "prefix_cache_hit"
        case generatedTokens = "generated_tokens"
        case prefillMs = "prefill_ms"
        case decodeMs = "decode_ms"
        case prefillTokPerSec = "prefill_tok_per_sec"
        case decodeTokPerSec = "decode_tok_per_sec"
        case decodeForwardPasses = "decode_forward_passes"
        case totalForwardPasses = "total_forward_passes"
        case draftsProposed = "drafts_proposed"
        case draftTokensProposed = "draft_tokens_proposed"
        case draftTokensAccepted = "draft_tokens_accepted"
        case acceptanceRatePct = "acceptance_rate_pct"
        case meanTokensPerStep = "mean_tokens_per_step"
    }

    var passesSaved: Int {
        max(0, generatedTokens - totalForwardPasses)
    }
}

struct EngineHealth: Codable, Equatable {
    let status: String
    let model: String
    let arch: String
    let device: String
    let isMetal: Bool
    let maxCtx: Int
    let kvUsed: Int
    let nLayers: Int
    let hiddenDim: Int
    let vocabSize: Int
    let samStates: Int
    let defaultMode: String
    let defaultMaxDraft: Int
    let hasVision: Bool?
    let mmproj: String?

    var visionEnabled: Bool {
        hasVision == true
    }

    enum CodingKeys: String, CodingKey {
        case status, model, arch, device, mmproj
        case isMetal = "is_metal"
        case maxCtx = "max_ctx"
        case kvUsed = "kv_used"
        case nLayers = "n_layers"
        case hiddenDim = "hidden_dim"
        case vocabSize = "vocab_size"
        case samStates = "sam_states"
        case defaultMode = "default_mode"
        case defaultMaxDraft = "default_max_draft"
        case hasVision = "has_vision"
    }
}

struct RaceResult: Codable, Equatable {
    let lossless: Bool
    let speedup: Double
    let vanillaText: String
    let specText: String
    let vanilla: Telemetry
    let spec: Telemetry

    enum CodingKeys: String, CodingKey {
        case lossless, speedup, vanilla, spec
        case vanillaText = "vanilla_text"
        case specText = "spec_text"
    }
}

enum GenerationPhase: Equatable {
    case idle
    case extractingText
    case encodingImage
    case waitingFirstToken
    case streaming
}

enum ChatRole: String, Codable {
    case user
    case assistant
}

struct ChatMessage: Identifiable, Equatable, Codable {
    let id: UUID
    let role: ChatRole
    var spans: [TokenSpan] = []
    var rawText: String = ""
    var userPrompt: String? = nil
    var displaySummary: String? = nil
    var imageThumbnails: [Data]? = nil
    var visionModeBadge: String? = nil
    var thinkingDurationSec: Double? = nil
    var telemetry: Telemetry?
    var stopped: Bool = false
    var errorText: String?

    init(
        id: UUID = UUID(),
        role: ChatRole,
        text: String = "",
        userPrompt: String? = nil,
        displaySummary: String? = nil,
        imageThumbnails: [Data]? = nil,
        visionModeBadge: String? = nil
    ) {
        self.id = id
        self.role = role
        self.rawText = text
        self.userPrompt = userPrompt
        self.displaySummary = displaySummary
        self.imageThumbnails = imageThumbnails
        self.visionModeBadge = visionModeBadge
    }

    mutating func append(span: TokenSpan) {
        rawText += span.text
        if let last = spans.last,
           last.origin == span.origin,
           last.step == span.step,
           last.stepEmitted == span.stepEmitted,
           last.stepDrafted == span.stepDrafted {
            spans[spans.count - 1] = TokenSpan(
                id: last.id,
                text: last.text + span.text,
                origin: last.origin,
                step: last.step,
                stepEmitted: last.stepEmitted,
                stepDrafted: last.stepDrafted
            )
        } else {
            spans.append(span)
        }
    }

    mutating func append(spans newSpans: [TokenSpan]) {
        guard !newSpans.isEmpty else { return }
        for span in newSpans {
            append(span: span)
        }
    }
}

struct Conversation: Identifiable, Equatable, Codable {
    let id: UUID
    var title: String
    var messages: [ChatMessage] = []

    init(id: UUID = UUID(), title: String = "New Chat", messages: [ChatMessage] = []) {
        self.id = id
        self.title = title
        self.messages = messages
    }
}

struct SystemPromptPreset: Identifiable, Equatable {
    let id: String
    let label: String
    let prompt: String

    static let presets: [SystemPromptPreset] = [
        SystemPromptPreset(
            id: "default",
            label: "Default",
            prompt: ""
        ),
        SystemPromptPreset(
            id: "code",
            label: "Code",
            prompt: "You are a sharp software engineer. Give exact, minimal, runnable code with brief explanations. When editing provided files, preserve existing style and interfaces."
        ),
        SystemPromptPreset(
            id: "review",
            label: "Review",
            prompt: "You are a senior systems code reviewer. Identify concrete bugs, edge cases, performance issues, and security risks concisely with exact fixes."
        ),
        SystemPromptPreset(
            id: "concise",
            label: "Concise",
            prompt: "Be extremely concise and direct. Skip filler words and answer with only what matters."
        ),
    ]
}

struct InferenceSettings: Equatable {
    var mode: String = "spec"
    var device: String = "auto"
    var contextLength: Int = 4096
    var highlightDrafts: Bool = false
    var enableThinking: Bool = true
    var temperature: Double = 0.0
    var maxTokens: Int = 512
    var maxDraftLen: Int = 7
    var systemPrompt: String = "You are a helpful, concise assistant."
    var systemPromptCustomized: Bool = false

    static func defaultSystemPrompt(for modelName: String, arch: String) -> String {
        let lower = modelName.lowercased()
        let archLower = arch.lowercased()
        if lower.contains("qwen") || archLower.contains("qwen") {
            return "You are Qwen, a helpful and concise assistant."
        }
        if lower.contains("llama") || archLower.contains("llama") {
            return "You are Llama, a helpful and concise assistant."
        }
        return "You are a helpful, concise assistant."
    }
}

enum TableAlignment: Equatable {
    case leading
    case center
    case trailing
}

enum MarkdownBlock: Identifiable, Equatable {
    case prose(id: Int, text: String)
    case code(id: Int, language: String, code: String)
    case table(id: Int, headers: [String], alignments: [TableAlignment], rows: [[String]])
    case rule(id: Int)
    case thinking(id: Int, text: String, isClosed: Bool)

    var id: Int {
        switch self {
        case .prose(let id, _): return id
        case .code(let id, _, _): return id
        case .table(let id, _, _, _): return id
        case .rule(let id): return id
        case .thinking(let id, _, _): return id
        }
    }

    static func parse(_ source: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock] = []
        var nextId = 0

        // Split out <think>...</think> segments (including an unclosed streaming block).
        var cursor = source.startIndex
        while cursor < source.endIndex {
            if let openRange = source.range(of: "<think>", range: cursor..<source.endIndex) {
                let before = String(source[cursor..<openRange.lowerBound])
                if !before.isEmpty {
                    appendNonThinkBlocks(before, into: &blocks, nextId: &nextId)
                }
                if let closeRange = source.range(of: "</think>", range: openRange.upperBound..<source.endIndex) {
                    let thought = String(source[openRange.upperBound..<closeRange.lowerBound])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !thought.isEmpty {
                        blocks.append(.thinking(id: nextId, text: thought, isClosed: true))
                        nextId += 1
                    }
                    cursor = closeRange.upperBound
                } else {
                    let thought = String(source[openRange.upperBound...])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    blocks.append(.thinking(id: nextId, text: thought, isClosed: false))
                    nextId += 1
                    cursor = source.endIndex
                }
            } else {
                let rest = String(source[cursor...])
                if !rest.isEmpty {
                    appendNonThinkBlocks(rest, into: &blocks, nextId: &nextId)
                }
                break
            }
        }
        return blocks
    }

    private static func appendNonThinkBlocks(_ text: String, into blocks: inout [MarkdownBlock], nextId: inout Int) {
        let parts = text.components(separatedBy: "```")
        for (idx, part) in parts.enumerated() {
            if idx % 2 == 1 {
                if let nl = part.firstIndex(of: "\n") {
                    let lang = String(part[..<nl]).trimmingCharacters(in: .whitespaces)
                    var code = String(part[part.index(after: nl)...])
                    if code.hasSuffix("\n") {
                        code.removeLast()
                    }
                    blocks.append(.code(id: nextId, language: lang.isEmpty ? "code" : lang, code: code))
                } else {
                    let trimmedLang = part.trimmingCharacters(in: .whitespaces)
                    let isSingleToken = !trimmedLang.isEmpty && !trimmedLang.contains(" ") && part.count <= 24
                    if isSingleToken {
                        blocks.append(.code(id: nextId, language: trimmedLang, code: ""))
                    } else {
                        blocks.append(.code(id: nextId, language: "code", code: part))
                    }
                }
                nextId += 1
            } else {
                parseProseTablesAndRules(part, into: &blocks, nextId: &nextId)
            }
        }
    }

    private static func parseProseTablesAndRules(_ text: String, into blocks: inout [MarkdownBlock], nextId: inout Int) {
        let lines = text.components(separatedBy: "\n")
        var proseBuf: [String] = []

        func flushProse() {
            let joined = proseBuf.joined(separator: "\n").trimmingCharacters(in: .newlines)
            if !joined.isEmpty {
                blocks.append(.prose(id: nextId, text: joined))
                nextId += 1
            }
            proseBuf.removeAll(keepingCapacity: true)
        }

        var i = 0
        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            if isHorizontalRule(trimmed) {
                flushProse()
                blocks.append(.rule(id: nextId))
                nextId += 1
                i += 1
                continue
            }

            if i + 1 < lines.count,
               line.contains("|"),
               let alignments = parseTableSeparator(lines[i + 1]) {
                let headers = splitTableRow(line)
                if headers.count == alignments.count && !headers.isEmpty {
                    flushProse()
                    var rows: [[String]] = []
                    i += 2
                    while i < lines.count {
                        let rLine = lines[i]
                        let rTrim = rLine.trimmingCharacters(in: .whitespaces)
                        if rTrim.isEmpty || !rTrim.contains("|") {
                            break
                        }
                        var cells = splitTableRow(rLine)
                        if cells.count < headers.count {
                            cells.append(contentsOf: Array(repeating: "", count: headers.count - cells.count))
                        } else if cells.count > headers.count {
                            cells = Array(cells.prefix(headers.count))
                        }
                        rows.append(cells)
                        i += 1
                    }
                    blocks.append(.table(id: nextId, headers: headers, alignments: alignments, rows: rows))
                    nextId += 1
                    continue
                }
            }

            proseBuf.append(line)
            i += 1
        }
        flushProse()
    }

    private static func isHorizontalRule(_ trimmed: String) -> Bool {
        let stripped = trimmed.filter { $0 != " " && $0 != "\t" }
        guard stripped.count >= 3 else { return false }
        let ch = stripped.first!
        guard ch == "-" || ch == "*" || ch == "_" else { return false }
        return stripped.allSatisfy { $0 == ch }
    }

    private static func splitTableRow(_ line: String) -> [String] {
        var s = line.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("|") { s.removeFirst() }
        if s.hasSuffix("|") { s.removeLast() }
        return s.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }

    private static func parseTableSeparator(_ line: String) -> [TableAlignment]? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.contains("|"), trimmed.contains("-") else { return nil }
        let cells = splitTableRow(trimmed)
        guard !cells.isEmpty else { return nil }
        var alignments: [TableAlignment] = []
        for cell in cells {
            guard !cell.isEmpty else { return nil }
            let leftColon = cell.hasPrefix(":")
            let rightColon = cell.hasSuffix(":")
            var mid = cell[...]
            if leftColon { mid = mid.dropFirst() }
            if rightColon { mid = mid.dropLast() }
            guard mid.count >= 3, mid.allSatisfy({ $0 == "-" }) else { return nil }
            if leftColon && rightColon {
                alignments.append(.center)
            } else if rightColon {
                alignments.append(.trailing)
            } else {
                alignments.append(.leading)
            }
        }
        return alignments
    }
}
