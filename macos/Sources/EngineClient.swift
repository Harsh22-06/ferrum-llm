import AppKit
import Foundation
import UniformTypeIdentifiers

enum EngineStatus: Equatable {
    case idle
    case starting(String)
    case ready
    case failed(String)
}

@MainActor
final class EngineClient: ObservableObject {
    @Published var models: [LocalModel] = []
    @Published var selectedModelPath: String?
    @Published var status: EngineStatus = .idle
    @Published var health: EngineHealth?
    @Published var lastTelemetry: Telemetry?
    @Published var sparkHistory: [Int] = []
    @Published var raceResult: RaceResult?
    @Published var isGenerating = false
    @Published var generationPhase: GenerationPhase = .idle
    @Published var isRacing = false

    @Published var conversations: [Conversation] = [Conversation()]
    @Published var activeConversationID: UUID
    @Published var settings = InferenceSettings()

    private var serverProcess: Process?
    private var serverPort: UInt16 = 18420
    private var streamTask: Task<Void, Never>?
    private var bootTask: Task<Void, Never>?
    /// In-memory OpenAI data URIs for active-session multi-turn vision follow-ups (kept out of disk JSON).
    private var sessionImageURIs: [UUID: [String]] = [:]
    /// In-memory full-resolution image preview items for lightbox display (kept out of disk JSON).
    private var sessionPreviewImages: [UUID: [ImagePreviewItem]] = [:]

    private var baseURL: URL {
        URL(string: "http://127.0.0.1:\(serverPort)")!
    }

    var apiEndpointURL: String {
        "http://127.0.0.1:\(serverPort)/v1"
    }

    var modelsDirectory: URL {
        let fm = FileManager.default
        let repoModels = fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ferrum-llm/models")
        if fm.fileExists(atPath: repoModels.path) {
            return repoModels
        }
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSupport.appendingPathComponent("Ferrum/models", isDirectory: true)
    }

    init() {
        let loaded = ConversationStore.load()
        self.conversations = loaded
        self.activeConversationID = loaded[0].id
        discoverModels()
        if let preferred = defaultModel(from: models) {
            selectedModelPath = preferred.path
            startModel(preferred)
        }
    }

    var activeConversationIndex: Int {
        conversations.firstIndex(where: { $0.id == activeConversationID }) ?? 0
    }

    var activeConversation: Conversation {
        conversations[activeConversationIndex]
    }

    var selectedModel: LocalModel? {
        models.first(where: { $0.path == selectedModelPath })
    }

    private func defaultModel(from list: [LocalModel]) -> LocalModel? {
        if let coder = list.first(where: { $0.name.lowercased().contains("3b") }) {
            return coder
        }
        return list.first
    }

    func discoverModels() {
        var searchDirs: [URL] = []
        let fm = FileManager.default
        let bundleURL = Bundle.main.bundleURL
        searchDirs.append(bundleURL.deletingLastPathComponent().appendingPathComponent("models"))
        searchDirs.append(bundleURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("models"))
        searchDirs.append(URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("models"))
        searchDirs.append(fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ferrum-llm/models"))
        searchDirs.append(modelsDirectory)

        var seen = Set<String>()
        var found: [LocalModel] = []

        for dir in searchDirs {
            guard let items = try? fm.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: [.fileSizeKey],
                options: [.skipsHiddenFiles]
            ) else { continue }

            let ggufItems = items.filter { $0.pathExtension.lowercased() == "gguf" }
            let mmprojNames = ggufItems
                .map { $0.lastPathComponent.lowercased() }
                .filter { $0.contains("mmproj") }

            for url in ggufItems {
                let lowerName = url.lastPathComponent.lowercased()
                if lowerName.contains("mmproj") {
                    continue
                }
                let resolved = url.resolvingSymlinksInPath().path
                guard seen.insert(resolved).inserted else { continue }
                let attrs = try? url.resourceValues(forKeys: [.fileSizeKey])
                let size = Int64(attrs?.fileSize ?? 0)
                let visionReady = Self.hasMatchingVisionProjector(modelLower: lowerName, mmprojNames: mmprojNames)
                found.append(LocalModel(name: url.lastPathComponent, path: resolved, sizeBytes: size, hasVision: visionReady))
            }
        }

        found.sort { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        models = found
    }

    /// Check whether a local GGUF model has a compatible `mmproj` projector in the same folder.
    /// Gemma-3 1B is text-only; Gemma-3 4B/12B/27B support native SigLIP vision when paired with a matching mmproj.
    private static func hasMatchingVisionProjector(modelLower: String, mmprojNames: [String]) -> Bool {
        guard !mmprojNames.isEmpty else { return false }
        guard modelLower.contains("gemma-3-") || modelLower.contains("gemma3-") else { return false }
        if modelLower.contains("-1b") { return false }

        for sizeTag in ["4b", "12b", "27b"] where modelLower.contains(sizeTag) {
            return mmprojNames.contains { mp in
                mp.contains(sizeTag) || (!mp.contains("4b") && !mp.contains("12b") && !mp.contains("27b"))
            }
        }
        return false
    }

    var preferredVisionModel: LocalModel? {
        models.first(where: \.hasVision)
    }

    private func locateBinary() -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("ferrum-llm"))
        }
        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        candidates.append(bundleParent.appendingPathComponent("target/release/ferrum-llm"))
        candidates.append(bundleParent.deletingLastPathComponent().appendingPathComponent("target/release/ferrum-llm"))
        candidates.append(URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("target/release/ferrum-llm"))
        candidates.append(fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ferrum-llm/target/release/ferrum-llm"))

        return candidates.first { fm.isExecutableFile(atPath: $0.path) }
    }

    func addModelFromPanel() {
        let panel = NSOpenPanel()
        panel.title = "Open GGUF Model"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let ggufType = UTType(filenameExtension: "gguf") {
            panel.allowedContentTypes = [ggufType]
        }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let resolved = url.resolvingSymlinksInPath().path
        if !models.contains(where: { $0.path == resolved }) {
            let attrs = try? url.resourceValues(forKeys: [.fileSizeKey])
            let dirItems = (try? FileManager.default.contentsOfDirectory(atPath: url.deletingLastPathComponent().path)) ?? []
            let mmprojs = dirItems.map { $0.lowercased() }.filter { $0.hasSuffix(".gguf") && $0.contains("mmproj") }
            let visionReady = Self.hasMatchingVisionProjector(modelLower: url.lastPathComponent.lowercased(), mmprojNames: mmprojs)
            let model = LocalModel(name: url.lastPathComponent, path: resolved, sizeBytes: Int64(attrs?.fileSize ?? 0), hasVision: visionReady)
            models.append(model)
            models.sort { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        }
        if let model = models.first(where: { $0.path == resolved }) {
            switchModel(to: model)
        }
    }

    func switchModel(to model: LocalModel) {
        guard model.path != selectedModelPath || status != .ready else { return }
        selectedModelPath = model.path
        startModel(model)
    }

    func restartCurrentModel() {
        guard let model = selectedModel else { return }
        startModel(model)
    }

    func startModel(_ model: LocalModel) {
        cancelGeneration()
        bootTask?.cancel()
        stopServerProcess()

        guard let binary = locateBinary() else {
            status = .failed("ferrum-llm binary not found")
            return
        }

        status = .starting(model.shortName)
        health = nil
        lastTelemetry = nil
        sparkHistory = []
        raceResult = nil

        let chosenPort = pickPort()
        serverPort = chosenPort

        let proc = Process()
        proc.executableURL = binary
        proc.arguments = [
            "--model", model.path,
            "--device", settings.device,
            "--ctx-len", String(settings.contextLength),
            "--serve",
            "--host", "127.0.0.1",
            "--port", String(chosenPort),
            "--max-draft-len", String(settings.maxDraftLen),
        ]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()

        do {
            try proc.run()
            serverProcess = proc
        } catch {
            status = .failed("Failed to launch engine: \(error.localizedDescription)")
            return
        }

        bootTask = Task { [weak self] in
            guard let self else { return }
            let deadline = Date().addingTimeInterval(45)
            while Date() < deadline {
                if Task.isCancelled { return }
                if let p = self.serverProcess, !p.isRunning {
                    self.status = .failed("Engine exited (status \(p.terminationStatus))")
                    return
                }
                if let h = await self.fetchHealth() {
                    self.health = h
                    if !self.settings.systemPromptCustomized {
                        self.settings.systemPrompt = InferenceSettings.defaultSystemPrompt(
                            for: h.model,
                            arch: h.arch
                        )
                    }
                    self.status = .ready
                    return
                }
                try? await Task.sleep(nanoseconds: 180_000_000)
            }
            if !Task.isCancelled {
                self.status = .failed("Timed out waiting for engine")
            }
        }
    }

    private func pickPort() -> UInt16 {
        let candidate = UInt16(18420 + Int.random(in: 0..<40))
        return candidate
    }

    private func stopServerProcess() {
        if let proc = serverProcess {
            if proc.isRunning {
                proc.terminate()
                proc.waitUntilExit()
            }
            serverProcess = nil
        }
    }

    func shutdown() {
        cancelGeneration()
        bootTask?.cancel()
        stopServerProcess()
    }

    func refreshHealth() async {
        if let h = await fetchHealth() {
            health = h
        }
    }

    private func fetchHealth() async -> EngineHealth? {
        let url = baseURL.appendingPathComponent("health")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        guard let (data, resp) = try? await URLSession.shared.data(for: req),
              let http = resp as? HTTPURLResponse,
              http.statusCode == 200 else {
            return nil
        }
        return try? JSONDecoder().decode(EngineHealth.self, from: data)
    }

    func newConversation() {
        cancelGeneration()
        let conv = Conversation()
        conversations.insert(conv, at: 0)
        activeConversationID = conv.id
        sessionImageURIs.removeAll()
        sessionPreviewImages.removeAll()
        sparkHistory = []
        persist()
        Task { await resetContext() }
    }

    func renameConversation(_ conv: Conversation, title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let idx = conversations.firstIndex(where: { $0.id == conv.id }) else { return }
        conversations[idx].title = trimmed
        persist()
    }

    func deleteConversation(_ conv: Conversation) {
        if conv.id == activeConversationID {
            cancelGeneration()
        }
        conversations.removeAll { $0.id == conv.id }
        if conversations.isEmpty {
            let fresh = Conversation()
            conversations.append(fresh)
            activeConversationID = fresh.id
        } else if !conversations.contains(where: { $0.id == activeConversationID }) {
            activeConversationID = conversations[0].id
        }
        persist()
    }

    func regenerateLastAssistant() {
        guard status == .ready, !isGenerating else { return }
        let idx = activeConversationIndex
        guard let last = conversations[idx].messages.last, last.role == .assistant else { return }
        conversations[idx].messages.removeLast()
        guard let userIdx = conversations[idx].messages.lastIndex(where: { $0.role == .user }) else { return }
        let userText = conversations[idx].messages[userIdx].rawText
        let userSummary = conversations[idx].messages[userIdx].displaySummary
        conversations[idx].messages.removeSubrange(userIdx...)
        sendMessage(text: userText, attachments: [], displaySummaryOverride: userSummary)
    }

    func editMessage(id: UUID) -> String? {
        guard !isGenerating else { return nil }
        let idx = activeConversationIndex
        guard let mIdx = conversations[idx].messages.firstIndex(where: { $0.id == id }) else { return nil }
        let msg = conversations[idx].messages[mIdx]
        let text = (msg.userPrompt?.isEmpty == false ? msg.userPrompt : nil) ?? msg.rawText
        conversations[idx].messages.removeSubrange(mIdx...)
        persist()
        return text
    }

    func lastUserPrompt() -> String? {
        guard let lastUser = activeConversation.messages.last(where: { $0.role == .user }) else {
            return nil
        }
        if let prompt = lastUser.userPrompt, !prompt.isEmpty {
            return prompt
        }
        return lastUser.rawText.isEmpty ? nil : lastUser.rawText
    }

    func previewItems(for message: ChatMessage) -> [ImagePreviewItem] {
        if let cached = sessionPreviewImages[message.id], !cached.isEmpty {
            return cached
        }
        guard let thumbs = message.imageThumbnails, !thumbs.isEmpty else { return [] }
        let badge = message.visionModeBadge ?? "Vision"
        return thumbs.enumerated().map { idx, data in
            var item = ImagePreviewItem.fromStoredData(data, index: idx, modeBadge: badge)
            item = ImagePreviewItem(
                id: Self.stableImageID(messageID: message.id, index: idx),
                imageData: item.imageData,
                filename: item.filename,
                width: item.width,
                height: item.height,
                byteCount: item.byteCount,
                modeBadge: item.modeBadge
            )
            return item
        }
    }

    private static func stableImageID(messageID: UUID, index: Int) -> UUID {
        var bytes = messageID.uuid
        bytes.15 ^= UInt8(truncatingIfNeeded: index &+ 1)
        bytes.14 ^= UInt8(truncatingIfNeeded: (index >> 8) &+ 17)
        return UUID(uuid: bytes)
    }

    private func persist() {
        ConversationStore.save(conversations)
    }

    func resetContext() async {
        cancelGeneration()
        sessionImageURIs.removeAll()
        sessionPreviewImages.removeAll()
        sparkHistory = []
        lastTelemetry = nil
        raceResult = nil
        guard status == .ready else { return }
        var req = URLRequest(url: baseURL.appendingPathComponent("api/reset"))
        req.httpMethod = "POST"
        _ = try? await URLSession.shared.data(for: req)
        await refreshHealth()
    }

    func resetDefaultSystemPrompt() {
        settings.systemPromptCustomized = false
        if let h = health {
            settings.systemPrompt = InferenceSettings.defaultSystemPrompt(for: h.model, arch: h.arch)
        } else {
            settings.systemPrompt = "You are a helpful, concise assistant."
        }
    }

    func cancelGeneration() {
        streamTask?.cancel()
        streamTask = nil
        isGenerating = false
        generationPhase = .idle
    }

    func sendMessage(
        text: String,
        attachments: [AttachedFile],
        codebase: AttachedCodebase? = nil,
        attachedImages: [AttachedImage] = [],
        displaySummaryOverride: String? = nil
    ) {
        guard status == .ready, !isGenerating else { return }

        let trimmedUser = text.trimmingCharacters(in: .whitespacesAndNewlines)

        // OCR fallback path when current model does not have native SigLIP vision
        if !attachedImages.isEmpty && health?.visionEnabled != true {
            let convIdx = activeConversationIndex
            if conversations[convIdx].messages.isEmpty {
                let fallbackTitle = attachedImages.first?.filename ?? codebase?.rootName ?? attachments.first?.name ?? "Chat"
                let preview = (trimmedUser.isEmpty ? fallbackTitle : trimmedUser)
                    .replacingOccurrences(of: "\n", with: " ")
                conversations[convIdx].title = String(preview.prefix(36))
            }

            let imgNames = attachedImages.map { "Image `\($0.filename)` (OCR)" }.joined(separator: "  ·  ")
            let summary = displaySummaryOverride ?? (imgNames + (trimmedUser.isEmpty ? "" : "\n\n\(trimmedUser)"))
            let thumbs = attachedImages.map(\.thumbnailJPEG)
            let userMsg = ChatMessage(
                role: .user,
                text: trimmedUser,
                userPrompt: trimmedUser.isEmpty ? nil : trimmedUser,
                displaySummary: summary,
                imageThumbnails: thumbs,
                visionModeBadge: "OCR"
            )
            sessionPreviewImages[userMsg.id] = attachedImages.map {
                ImagePreviewItem(attached: $0, isNativeVision: false)
            }
            let assistantMsg = ChatMessage(role: .assistant)
            let convID = conversations[convIdx].id
            let userID = userMsg.id
            let assistantID = assistantMsg.id

            conversations[convIdx].messages.append(userMsg)
            conversations[convIdx].messages.append(assistantMsg)
            sparkHistory = []
            isGenerating = true
            generationPhase = .extractingText

            streamTask = Task { [weak self] in
                guard let self else { return }
                var ocrBlocks: [String] = []
                for img in attachedImages {
                    if Task.isCancelled { break }
                    let recognized = await ImageHelper.recognizeText(in: img.encodedData)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if recognized.isEmpty {
                        ocrBlocks.append("[Image OCR: \(img.filename)]\n(No readable text detected by Apple Vision OCR)")
                    } else {
                        ocrBlocks.append("[Image OCR: \(img.filename)]\n\(recognized)")
                    }
                }

                if Task.isCancelled {
                    self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                        msg.stopped = true
                    }
                    self.isGenerating = false
                    self.generationPhase = .idle
                    self.streamTask = nil
                    self.persist()
                    return
                }

                var combinedParts: [String] = []
                if let codebase, !codebase.selectedFiles.isEmpty {
                    combinedParts.append(codebase.formattedPromptBlock())
                }
                for file in attachments {
                    let ext = (file.name as NSString).pathExtension
                    combinedParts.append("File `\(file.name)`:\n```\(ext)\n\(file.content)\n```")
                }
                combinedParts.append(contentsOf: ocrBlocks)
                if !trimmedUser.isEmpty {
                    combinedParts.append(trimmedUser)
                }
                let combinedText = combinedParts.joined(separator: "\n\n")

                self.mutateMessage(convID: convID, msgID: userID) { msg in
                    msg.rawText = combinedText
                }

                guard let req = self.buildCompletionRequest(forConversationID: convID) else {
                    self.isGenerating = false
                    self.generationPhase = .idle
                    self.streamTask = nil
                    return
                }
                self.generationPhase = .waitingFirstToken
                await self.streamCompletion(convID: convID, assistantID: assistantID, request: req)
            }
            return
        }

        var parts: [String] = []
        var summaryParts: [String] = []

        if let codebase, !codebase.selectedFiles.isEmpty {
            parts.append(codebase.formattedPromptBlock())
            summaryParts.append(codebase.summaryHeader())
        }
        for file in attachments {
            let ext = (file.name as NSString).pathExtension
            parts.append("File `\(file.name)`:\n```\(ext)\n\(file.content)\n```")
            summaryParts.append("File `\(file.name)`")
        }
        if !trimmedUser.isEmpty {
            parts.append(trimmedUser)
        }
        let composed = parts.joined(separator: "\n\n")
        guard !composed.isEmpty || !attachedImages.isEmpty else { return }

        let displaySummary: String? = displaySummaryOverride ?? (
            summaryParts.isEmpty
                ? nil
                : (summaryParts.joined(separator: "  ·  ") + (trimmedUser.isEmpty ? "" : "\n\n\(trimmedUser)"))
        )
        let thumbs = attachedImages.isEmpty ? nil : attachedImages.map(\.thumbnailJPEG)
        let badge: String? = attachedImages.isEmpty ? nil : "Vision"

        dispatchMessage(
            composedText: composed,
            visionImages: attachedImages,
            imageThumbnails: thumbs,
            visionModeBadge: badge,
            displaySummary: displaySummary,
            rawUserText: trimmedUser,
            fallbackTitleOverride: codebase?.rootName ?? attachments.first?.name ?? attachedImages.first?.filename
        )
    }

    private func dispatchMessage(
        composedText: String,
        visionImages: [AttachedImage],
        imageThumbnails: [Data]?,
        visionModeBadge: String?,
        displaySummary: String?,
        rawUserText: String,
        fallbackTitleOverride: String? = nil
    ) {
        guard !composedText.isEmpty || !visionImages.isEmpty else { return }

        let convIdx = activeConversationIndex
        if conversations[convIdx].messages.isEmpty {
            let fallbackTitle = fallbackTitleOverride ?? "Chat"
            let preview = (rawUserText.isEmpty ? fallbackTitle : rawUserText)
                .replacingOccurrences(of: "\n", with: " ")
            conversations[convIdx].title = String(preview.prefix(36))
        }

        let userMsg = ChatMessage(
            role: .user,
            text: composedText,
            userPrompt: rawUserText.isEmpty ? nil : rawUserText,
            displaySummary: displaySummary,
            imageThumbnails: imageThumbnails,
            visionModeBadge: visionModeBadge
        )
        if !visionImages.isEmpty {
            sessionImageURIs[userMsg.id] = visionImages.map(\.dataURI)
            sessionPreviewImages[userMsg.id] = visionImages.map {
                ImagePreviewItem(attached: $0, isNativeVision: true)
            }
        }
        conversations[convIdx].messages.append(userMsg)

        let assistantMsg = ChatMessage(role: .assistant)
        let assistantID = assistantMsg.id
        let convID = conversations[convIdx].id
        conversations[convIdx].messages.append(assistantMsg)

        sparkHistory = []
        isGenerating = true
        generationPhase = visionImages.isEmpty ? .waitingFirstToken : .encodingImage

        guard let req = buildCompletionRequest(forConversationID: convID) else {
            isGenerating = false
            generationPhase = .idle
            return
        }

        streamTask = Task { [weak self] in
            guard let self else { return }
            await self.streamCompletion(convID: convID, assistantID: assistantID, request: req)
        }
    }

    private func buildCompletionRequest(forConversationID convID: UUID) -> URLRequest? {
        guard let convIdx = conversations.firstIndex(where: { $0.id == convID }) else { return nil }
        var payloadMessages: [[String: Any]] = []
        let sys = settings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty {
            payloadMessages.append(["role": "system", "content": sys])
        }
        let isQwen3NoThink = (health?.arch == "qwen3") && !settings.enableThinking
        // Exclude the trailing empty assistant placeholder message
        let history = conversations[convIdx].messages.dropLast()
        let lastHistoryIdx = history.count - 1
        for (i, msg) in history.enumerated() {
            var contentText = msg.rawText
            if isQwen3NoThink && msg.role == .user && i == lastHistoryIdx {
                contentText = "/no_think\n" + contentText
            }
            if let uris = sessionImageURIs[msg.id], !uris.isEmpty, health?.visionEnabled == true {
                var contentParts: [[String: Any]] = uris.map { uri in
                    ["type": "image_url", "image_url": ["url": uri]]
                }
                if !contentText.isEmpty {
                    contentParts.append(["type": "text", "text": contentText])
                }
                payloadMessages.append(["role": msg.role.rawValue, "content": contentParts])
            } else {
                payloadMessages.append(["role": msg.role.rawValue, "content": contentText])
            }
        }

        let bodyDict: [String: Any] = [
            "messages": payloadMessages,
            "stream": true,
            "ferrum_trace": true,
            "mode": settings.mode,
            "max_draft_len": settings.maxDraftLen,
            "max_tokens": settings.maxTokens,
            "temperature": settings.temperature,
            "top_k": 40,
            "top_p": 0.9,
        ]
        guard let bodyData = try? JSONSerialization.data(withJSONObject: bodyDict) else {
            return nil
        }

        var req = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = bodyData
        req.timeoutInterval = 300
        return req
    }

    private func streamCompletion(convID: UUID, assistantID: UUID, request: URLRequest) async {
        // Coalesce rapid SSE deltas (~40 Hz) to eliminate per-token SwiftUI diff/layout thrash at 150+ tok/s.
        let flushInterval: TimeInterval = 0.025
        var pendingSpans: [TokenSpan] = []
        var pendingSparks: [Int] = []
        var lastStep = -1
        var lastFlushUptime = ProcessInfo.processInfo.systemUptime
        var hasReceivedFirstToken = false
        var accumulatedText = ""
        var thinkStartUptime: TimeInterval?
        var thinkDuration: Double?
        var pendingThinkDuration = false

        func flushPending() {
            guard !pendingSpans.isEmpty || !pendingSparks.isEmpty || pendingThinkDuration else { return }
            let spansToFlush = pendingSpans
            let sparksToFlush = pendingSparks
            let durToFlush = pendingThinkDuration ? thinkDuration : nil
            pendingSpans.removeAll(keepingCapacity: true)
            pendingSparks.removeAll(keepingCapacity: true)
            pendingThinkDuration = false

            if !spansToFlush.isEmpty || durToFlush != nil {
                self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                    msg.append(spans: spansToFlush)
                    if let dur = durToFlush {
                        msg.thinkingDurationSec = dur
                    }
                }
            }
            if !sparksToFlush.isEmpty {
                self.sparkHistory.append(contentsOf: sparksToFlush)
                if self.sparkHistory.count > 64 {
                    self.sparkHistory.removeFirst(self.sparkHistory.count - 64)
                }
            }
            lastFlushUptime = ProcessInfo.processInfo.systemUptime
        }

        do {
            let (bytes, response) = try await URLSession.shared.bytes(for: request)
            if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                throw URLError(.badServerResponse)
            }

            for try await line in bytes.lines {
                if Task.isCancelled { break }
                guard line.hasPrefix("data: ") else { continue }
                let raw = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                if raw == "[DONE]" { break }
                guard let data = raw.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                    continue
                }

                if let choices = obj["choices"] as? [[String: Any]],
                   let delta = choices.first?["delta"] as? [String: Any],
                   let content = delta["content"] as? String,
                   !content.isEmpty {
                    var origin: TokenOrigin = .standard
                    var step = 0
                    var stepEmitted = 1
                    var stepDrafted = 0
                    if let f = obj["ferrum"] as? [String: Any] {
                        if let oStr = f["origin"] as? String, let parsed = TokenOrigin(rawValue: oStr) {
                            origin = parsed
                        }
                        step = f["step"] as? Int ?? 0
                        stepEmitted = f["step_emitted"] as? Int ?? 1
                        stepDrafted = f["step_drafted"] as? Int ?? 0
                    }

                    accumulatedText += content
                    let now = ProcessInfo.processInfo.systemUptime
                    if thinkStartUptime == nil, accumulatedText.contains("<think>") {
                        thinkStartUptime = now
                    }
                    if let start = thinkStartUptime, thinkDuration == nil, accumulatedText.contains("</think>") {
                        thinkDuration = max(0.1, now - start)
                        pendingThinkDuration = true
                    }

                    if let last = pendingSpans.last,
                       last.origin == origin,
                       last.step == step,
                       last.stepEmitted == stepEmitted,
                       last.stepDrafted == stepDrafted {
                        pendingSpans[pendingSpans.count - 1] = TokenSpan(
                            id: last.id,
                            text: last.text + content,
                            origin: origin,
                            step: step,
                            stepEmitted: stepEmitted,
                            stepDrafted: stepDrafted
                        )
                    } else {
                        pendingSpans.append(TokenSpan(
                            text: content,
                            origin: origin,
                            step: step,
                            stepEmitted: stepEmitted,
                            stepDrafted: stepDrafted
                        ))
                    }

                    if step > 0 && step != lastStep {
                        pendingSparks.append(stepEmitted)
                        lastStep = step
                    }

                    if !hasReceivedFirstToken {
                        hasReceivedFirstToken = true
                        self.generationPhase = .streaming
                        flushPending()
                    } else if pendingThinkDuration || (now - lastFlushUptime >= flushInterval) {
                        flushPending()
                    }
                }

                if let telDict = obj["ferrum_telemetry"] as? [String: Any],
                   let telData = try? JSONSerialization.data(withJSONObject: telDict),
                   let tel = try? JSONDecoder().decode(Telemetry.self, from: telData) {
                    flushPending()
                    self.lastTelemetry = tel
                    self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                        msg.telemetry = tel
                    }
                }
            }
        } catch {
            if let start = thinkStartUptime, thinkDuration == nil {
                thinkDuration = max(0.1, ProcessInfo.processInfo.systemUptime - start)
                pendingThinkDuration = true
            }
            flushPending()
            if Task.isCancelled {
                self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                    msg.stopped = true
                }
            } else {
                self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                    msg.errorText = error.localizedDescription
                }
            }
        }

        if let start = thinkStartUptime, thinkDuration == nil {
            thinkDuration = max(0.1, ProcessInfo.processInfo.systemUptime - start)
            pendingThinkDuration = true
        }
        flushPending()

        if Task.isCancelled {
            self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                msg.stopped = true
            }
        }
        self.isGenerating = false
        self.generationPhase = .idle
        self.streamTask = nil
        self.persist()
        await self.refreshHealth()
    }

    func runRace(prompt: String?) async {
        guard status == .ready, !isGenerating, !isRacing else { return }
        isRacing = true
        defer { isRacing = false }

        var payload: [String: Any] = [
            "max_tokens": min(256, settings.maxTokens),
            "max_draft_len": settings.maxDraftLen,
            "system": settings.systemPrompt,
        ]
        if let p = prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !p.isEmpty {
            let isQwen3NoThink = (health?.arch == "qwen3") && !settings.enableThinking
            payload["prompt"] = isQwen3NoThink ? "/no_think\n" + p : p
        } else if (health?.arch == "qwen3") && !settings.enableThinking {
            payload["prompt"] = "/no_think\nWrite a clean Rust struct `MetricsWindow` with `window_id`, `tenant_id`, `request_count`, `error_count`, `latency_sum_ms`, and `max_latency_ms`, plus `new`, `record`, and `mean_latency_ms` methods."
        }
        guard let body = try? JSONSerialization.data(withJSONObject: payload) else { return }

        var req = URLRequest(url: baseURL.appendingPathComponent("api/benchmark"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        req.timeoutInterval = 300

        if let (data, resp) = try? await URLSession.shared.data(for: req),
           let http = resp as? HTTPURLResponse,
           http.statusCode == 200,
           let res = try? JSONDecoder().decode(RaceResult.self, from: data) {
            raceResult = res
            lastTelemetry = res.spec
            await refreshHealth()
        }
    }

    private func mutateMessage(convID: UUID, msgID: UUID, _ body: (inout ChatMessage) -> Void) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }) else {
            return
        }
        body(&conversations[cIdx].messages[mIdx])
    }
}
