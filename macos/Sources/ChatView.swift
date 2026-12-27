import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ChatView: View {
    @ObservedObject var client: EngineClient
    @Binding var draftText: String
    @Binding var attachments: [AttachedFile]
    @Binding var attachedImages: [AttachedImage]
    let focusComposerTrigger: Int

    @State private var attachedCodebase: AttachedCodebase?
    @State private var pendingCodebase: AttachedCodebase?
    @State private var attachmentNotice: String?
    @State private var keyMonitor: Any?
    @State private var isDropTargeted = false
    @State private var lightboxItem: ImagePreviewItem?
    @State private var lastScrollUptime: TimeInterval = 0
    @FocusState private var isComposerFocused: Bool

    private var canSend: Bool {
        client.status == .ready && !client.isGenerating &&
            (!draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                !attachments.isEmpty ||
                !attachedImages.isEmpty ||
                (attachedCodebase?.selectedFiles.isEmpty == false))
    }

    var body: some View {
        ZStack {
            Color(red: 0.045, green: 0.052, blue: 0.07)
                .ignoresSafeArea()

            VStack(spacing: 0) {
                if client.activeConversation.messages.isEmpty {
                    emptyState
                } else {
                    messageList
                }
                composerBar
            }

            if isDropTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Color(red: 0.95, green: 0.45, blue: 0.12), style: StrokeStyle(lineWidth: 2, dash: [6, 6]))
                    .background(Color.black.opacity(0.45))
                    .overlay(
                        Text("Drop images, folders, or code files")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(.white.opacity(0.9))
                    )
                    .padding(16)
            }
        }
        .onAppear {
            installKeyMonitor()
            isComposerFocused = true
        }
        .onDisappear { removeKeyMonitor() }
        .onChange(of: focusComposerTrigger) { _, _ in
            isComposerFocused = true
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers)
        }
        .sheet(item: $lightboxItem) { item in
            ImageLightboxSheet(item: item)
        }
        .sheet(item: $pendingCodebase) { candidate in
            CodebaseSheet(
                codebase: candidate,
                contextLength: client.settings.contextLength,
                onBumpContext: { newCtx in
                    client.settings.contextLength = newCtx
                    client.restartCurrentModel()
                },
                onAttach: { chosen in
                    attachedCodebase = chosen.selectedFiles.isEmpty ? nil : chosen
                    pendingCodebase = nil
                },
                onCancel: {
                    pendingCodebase = nil
                }
            )
        }
    }

    private var emptyState: some View {
        VStack(spacing: 14) {
            Spacer()
            FerrumMark(size: 52)

            if let model = client.selectedModel {
                Text(model.shortName)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(.white.opacity(0.82))
            } else {
                Text("Select a GGUF model to begin")
                    .font(.system(size: 13.5))
                    .foregroundStyle(.secondary)
            }

            statusLine
            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var statusLine: some View {
        switch client.status {
        case .ready:
            HStack(spacing: 6) {
                Circle()
                    .fill(Color(red: 0.16, green: 0.78, blue: 0.56))
                    .frame(width: 6, height: 6)
                Text(client.health?.device ?? "Ready")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        case .starting(let name):
            HStack(spacing: 6) {
                ProgressView()
                    .controlSize(.mini)
                Text("Loading \(name)…")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        case .failed(let msg):
            Text(msg)
                .font(.system(size: 11.5, design: .monospaced))
                .foregroundStyle(Color.red.opacity(0.9))
        case .idle:
            EmptyView()
        }
    }

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(spacing: 18) {
                    ForEach(client.activeConversation.messages) { msg in
                        let isLast = msg.id == client.activeConversation.messages.last?.id
                        let isStreamingRow = client.isGenerating && isLast
                        MessageRow(
                            message: msg,
                            highlightDrafts: client.settings.highlightDrafts,
                            isStreaming: isStreamingRow,
                            activePhase: isStreamingRow ? client.generationPhase : .idle,
                            canRegenerate: isLast && msg.role == .assistant && !client.isGenerating && client.status == .ready,
                            previewItems: client.previewItems(for: msg),
                            onPreviewImage: { item in
                                lightboxItem = item
                            },
                            onRegenerate: { client.regenerateLastAssistant() },
                            onEdit: {
                                if let edited = client.editMessage(id: msg.id) {
                                    draftText = edited
                                    isComposerFocused = true
                                }
                            }
                        )
                        .equatable()
                        .id(msg.id)
                    }
                    Color.clear.frame(height: 8).id("bottom")
                }
                .frame(maxWidth: 760)
                .padding(.horizontal, 28)
                .padding(.top, 20)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: client.activeConversation.messages.count) { _, _ in
                lastScrollUptime = ProcessInfo.processInfo.systemUptime
                withAnimation(.easeOut(duration: 0.16)) {
                    proxy.scrollTo("bottom", anchor: .bottom)
                }
            }
            .onChange(of: client.activeConversation.messages.last?.rawText) { _, _ in
                let now = ProcessInfo.processInfo.systemUptime
                guard now - lastScrollUptime >= 0.06 else { return }
                lastScrollUptime = now
                proxy.scrollTo("bottom", anchor: .bottom)
            }
        }
    }

    private var composerBar: some View {
        VStack(spacing: 8) {
            if let notice = attachmentNotice {
                HStack(spacing: 6) {
                    Image(systemName: "info.circle")
                        .font(.system(size: 10.5))
                    Text(notice)
                        .font(.system(size: 11))
                    Spacer()
                    Button(action: { attachmentNotice = nil }) {
                        Image(systemName: "xmark")
                            .font(.system(size: 9, weight: .bold))
                    }
                    .buttonStyle(.plain)
                }
                .foregroundStyle(Color(red: 0.96, green: 0.65, blue: 0.14))
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Color(red: 0.96, green: 0.65, blue: 0.14).opacity(0.12), in: RoundedRectangle(cornerRadius: 7))
            }

            if !attachedImages.isEmpty && client.health?.visionEnabled != true,
               let visionModel = client.preferredVisionModel {
                let isSwitchingToVision: Bool = {
                    if client.selectedModelPath == visionModel.path, case .starting = client.status {
                        return true
                    }
                    return false
                }()
                HStack(spacing: 8) {
                    if isSwitchingToVision {
                        ProgressView()
                            .controlSize(.mini)
                        Text("Loading \(visionModel.shortName) with Vision… Draft & images preserved.")
                            .font(.system(size: 11))
                            .foregroundStyle(.white.opacity(0.84))
                            .lineLimit(1)
                            .truncationMode(.tail)
                        Spacer(minLength: 4)
                    } else {
                        Image(systemName: "eye")
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                        Text("\(client.selectedModel?.shortName ?? "Current model") is text-only (uses OCR). Switch to \(visionModel.shortName) to analyze visuals.")
                            .font(.system(size: 11))
                            .foregroundStyle(.white.opacity(0.84))
                            .lineLimit(1)
                            .truncationMode(.tail)
                        Spacer(minLength: 4)
                        Button("Switch") {
                            client.switchModel(to: visionModel)
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.18), in: Capsule())
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.24), lineWidth: 1))
            }

            if !attachments.isEmpty || !attachedImages.isEmpty || attachedCodebase != nil {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(attachedImages) { img in
                            let isNativeVision = client.health?.visionEnabled == true
                            let badgeText = isNativeVision ? "Vision" : "OCR"
                            let badgeColor = isNativeVision
                                ? Color(red: 0.28, green: 0.85, blue: 0.62)
                                : Color(red: 0.96, green: 0.65, blue: 0.14)
                            HStack(spacing: 7) {
                                Button(action: {
                                    lightboxItem = ImagePreviewItem(attached: img, isNativeVision: isNativeVision)
                                }) {
                                    HStack(spacing: 7) {
                                        Image(nsImage: img.thumbnail)
                                            .resizable()
                                            .aspectRatio(contentMode: .fill)
                                            .frame(width: 28, height: 28)
                                            .clipShape(RoundedRectangle(cornerRadius: 5))
                                        VStack(alignment: .leading, spacing: 1) {
                                            Text(img.filename)
                                                .font(.system(size: 10.5, weight: .medium))
                                                .lineLimit(1)
                                                .frame(maxWidth: 120, alignment: .leading)
                                            HStack(spacing: 4) {
                                                Text(badgeText)
                                                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                                                    .foregroundStyle(badgeColor)
                                                    .padding(.horizontal, 4)
                                                    .padding(.vertical, 1)
                                                    .background(badgeColor.opacity(0.16), in: Capsule())
                                                Text("\(img.width)×\(img.height)")
                                                    .font(.system(size: 9, design: .monospaced))
                                                    .foregroundStyle(.secondary)
                                            }
                                        }
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .help("Click to preview full image")

                                Button(action: {
                                    attachedImages.removeAll { $0.id == img.id }
                                }) {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 9, weight: .bold))
                                }
                                .buttonStyle(.plain)
                            }
                            .foregroundStyle(.white.opacity(0.9))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 7))
                            .overlay(RoundedRectangle(cornerRadius: 7).stroke(badgeColor.opacity(0.28), lineWidth: 1))
                        }

                        if let cb = attachedCodebase {
                            HStack(spacing: 6) {
                                Button(action: { pendingCodebase = cb }) {
                                    HStack(spacing: 5) {
                                        Image(systemName: "folder.fill")
                                            .font(.system(size: 10))
                                            .foregroundStyle(Color(red: 0.96, green: 0.65, blue: 0.14))
                                        Text("\(cb.rootName) · \(cb.selectedFiles.count) files · ~\(formatTokenCount(cb.totalTokens)) tok")
                                            .font(.system(size: 11, design: .monospaced))
                                    }
                                }
                                .buttonStyle(.plain)
                                .help("Click to edit attached files")
                                Button(action: { attachedCodebase = nil }) {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 9, weight: .bold))
                                }
                                .buttonStyle(.plain)
                            }
                            .foregroundStyle(.white.opacity(0.9))
                            .padding(.horizontal, 9)
                            .padding(.vertical, 4)
                            .background(Color(red: 0.96, green: 0.65, blue: 0.14).opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color(red: 0.96, green: 0.65, blue: 0.14).opacity(0.32), lineWidth: 1))
                        }

                        ForEach(attachments) { file in
                            HStack(spacing: 6) {
                                Image(systemName: "doc.text")
                                    .font(.system(size: 10))
                                Text("\(file.name) · \(file.formattedSize)")
                                    .font(.system(size: 11, design: .monospaced))
                                Button(action: {
                                    attachments.removeAll { $0.id == file.id }
                                }) {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 9, weight: .bold))
                                }
                                .buttonStyle(.plain)
                            }
                            .foregroundStyle(.white.opacity(0.82))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 6))
                        }
                    }
                }
            }

            HStack(alignment: .bottom, spacing: 6) {
                Button(action: pickFiles) {
                    Image(systemName: "paperclip")
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 26, height: 28)
                }
                .buttonStyle(.plain)
                .help("Attach file(s)")

                Button(action: pickFolder) {
                    Image(systemName: "folder.badge.plus")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(attachedCodebase != nil ? Color(red: 0.96, green: 0.65, blue: 0.14) : .secondary)
                        .frame(width: 26, height: 28)
                }
                .buttonStyle(.plain)
                .help("Attach codebase folder")

                Button(action: pickImages) {
                    Image(systemName: "photo.badge.plus")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(
                            !attachedImages.isEmpty
                                ? Color(red: 0.28, green: 0.85, blue: 0.62)
                                : .secondary
                        )
                        .frame(width: 26, height: 28)
                }
                .buttonStyle(.plain)
                .help(
                    client.health?.visionEnabled == true
                        ? "Attach image (native SigLIP vision)"
                        : "Attach image (Apple Vision OCR fallback)"
                )

                TextField("Message", text: $draftText, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13.5))
                    .lineLimit(1...8)
                    .focused($isComposerFocused)
                    .padding(.vertical, 5)
                    .onSubmit {
                        if canSend {
                            send()
                        }
                    }

                if client.health?.arch == "qwen3" {
                    Button(action: {
                        client.settings.enableThinking.toggle()
                    }) {
                        HStack(spacing: 4) {
                            Image(systemName: client.settings.enableThinking ? "brain" : "bolt.fill")
                                .font(.system(size: 9.5, weight: .semibold))
                            Text(client.settings.enableThinking ? "Think" : "Fast")
                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        }
                        .foregroundStyle(
                            client.settings.enableThinking
                                ? Color.white.opacity(0.78)
                                : Color(red: 0.28, green: 0.85, blue: 0.62)
                        )
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(
                            client.settings.enableThinking
                                ? Color.white.opacity(0.07)
                                : Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.16),
                            in: Capsule()
                        )
                    }
                    .buttonStyle(.plain)
                    .help(client.settings.enableThinking ? "Reasoning enabled (slower, deeper)" : "Fast /no_think mode (higher SAM acceptance)")
                    .padding(.bottom, 2)
                }

                if client.isGenerating {
                    Button(action: { client.cancelGeneration() }) {
                        Image(systemName: "stop.fill")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.white)
                            .frame(width: 28, height: 28)
                            .background(Color.red.opacity(0.82), in: Circle())
                    }
                    .buttonStyle(.plain)
                    .help("Stop generation (⌘.)")
                } else {
                    Button(action: send) {
                        Image(systemName: "arrow.up")
                            .font(.system(size: 12.5, weight: .bold))
                            .foregroundStyle(canSend ? .black : .white.opacity(0.35))
                            .frame(width: 28, height: 28)
                            .background(canSend ? Color.white : Color.white.opacity(0.1), in: Circle())
                    }
                    .buttonStyle(.plain)
                    .disabled(!canSend)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(Color.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.white.opacity(0.1), lineWidth: 1))
        }
        .frame(maxWidth: 760)
        .padding(.horizontal, 28)
        .padding(.top, 8)
        .padding(.bottom, 16)
    }

    private func send() {
        let text = draftText
        let files = attachments
        let cb = attachedCodebase
        let imgs = attachedImages
        draftText = ""
        attachments = []
        attachedCodebase = nil
        attachedImages = []
        attachmentNotice = nil
        client.sendMessage(text: text, attachments: files, codebase: cb, attachedImages: imgs)
    }

    private func pickImages() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image]
        panel.prompt = "Attach Image"
        guard panel.runModal() == .OK else { return }
        loadURLs(panel.urls)
    }

    private func installKeyMonitor() {
        removeKeyMonitor()
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)

            // ⌘V: paste image from clipboard when no plain text is present
            if flags == .command, event.charactersIgnoringModifiers?.lowercased() == "v" {
                let pb = NSPasteboard.general
                let hasPlainText = (pb.string(forType: .string)?.isEmpty == false)
                if !hasPlainText, let img = ImageHelper.fromPasteboard(pb) {
                    attachedImages.append(img)
                    attachmentNotice = nil
                    return nil
                }
                return event
            }

            // ⌘⌥M: focus composer
            if flags == [.command, .option], event.charactersIgnoringModifiers?.lowercased() == "m" {
                isComposerFocused = true
                return nil
            }

            // ↑ in empty focused composer: recall last user prompt for quick edit
            if event.keyCode == 126,
               flags.subtracting(.numericPad).subtracting(.function).isEmpty,
               isComposerFocused,
               draftText.isEmpty,
               !client.isGenerating,
               let previous = client.lastUserPrompt() {
                draftText = previous
                return nil
            }

            return event
        }
    }

    private func removeKeyMonitor() {
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }
    }

    private func pickFiles() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        loadURLs(panel.urls)
    }

    private func pickFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Index Folder"
        guard panel.runModal() == .OK, let folderURL = panel.url else { return }
        openCodebasePicker(for: folderURL)
    }

    private func openCodebasePicker(for folderURL: URL) {
        let budget = CodebaseIndexer.defaultTokenBudget(for: client.settings.contextLength)
        pendingCodebase = CodebaseIndexer.index(folderURL: folderURL, tokenBudget: budget)
    }

    private func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        var accepted = false
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                accepted = true
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    guard let url else { return }
                    Task { @MainActor in
                        loadURLs([url])
                    }
                }
            }
        }
        return accepted
    }

    private func loadURLs(_ urls: [URL]) {
        attachmentNotice = nil
        for url in urls {
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
                openCodebasePicker(for: url)
                continue
            }
            if ImageHelper.isImageURL(url) {
                if let img = ImageHelper.load(from: url) {
                    attachedImages.append(img)
                } else {
                    attachmentNotice = "Could not decode image `\(url.lastPathComponent)`."
                }
                continue
            }
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                  let size = attrs[.size] as? Int,
                  size <= 512 * 1024,
                  let text = try? String(contentsOf: url, encoding: .utf8) else {
                attachmentNotice = "Unsupported file `\(url.lastPathComponent)` (drop images, folders, or UTF-8 text ≤ 512 KB)."
                continue
            }
            attachments.append(AttachedFile(name: url.lastPathComponent, content: text))
        }
    }
}

private struct MessageRow: View, Equatable {
    let message: ChatMessage
    let highlightDrafts: Bool
    let isStreaming: Bool
    let activePhase: GenerationPhase
    let canRegenerate: Bool
    let previewItems: [ImagePreviewItem]
    let onPreviewImage: (ImagePreviewItem) -> Void
    let onRegenerate: () -> Void
    let onEdit: () -> Void

    @State private var isHovered = false
    @State private var copied = false
    @State private var showFullUserContext = false

    static func == (lhs: MessageRow, rhs: MessageRow) -> Bool {
        lhs.message == rhs.message &&
            lhs.highlightDrafts == rhs.highlightDrafts &&
            lhs.isStreaming == rhs.isStreaming &&
            lhs.activePhase == rhs.activePhase &&
            lhs.canRegenerate == rhs.canRegenerate &&
            lhs.previewItems == rhs.previewItems
    }

    var body: some View {
        if message.role == .user {
            VStack(alignment: .trailing, spacing: 4) {
                HStack {
                    Spacer(minLength: 80)
                    VStack(alignment: .leading, spacing: 6) {
                        if !previewItems.isEmpty {
                            HStack(spacing: 8) {
                                ForEach(previewItems) { item in
                                    if let nsImg = NSImage(data: item.imageData) {
                                        Button(action: { onPreviewImage(item) }) {
                                            Image(nsImage: nsImg)
                                                .resizable()
                                                .aspectRatio(contentMode: .fill)
                                                .frame(width: 96, height: 96)
                                                .clipShape(RoundedRectangle(cornerRadius: 8))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 8)
                                                        .stroke(Color.white.opacity(0.14), lineWidth: 1)
                                                )
                                        }
                                        .buttonStyle(.plain)
                                        .help("Click to preview full image")
                                    }
                                }
                                if let badge = message.visionModeBadge {
                                    let isNative = badge == "Vision"
                                    let color = isNative
                                        ? Color(red: 0.28, green: 0.85, blue: 0.62)
                                        : Color(red: 0.96, green: 0.65, blue: 0.14)
                                    Text(badge)
                                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(color)
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(color.opacity(0.16), in: Capsule())
                                }
                            }
                        }
                        if let summary = message.displaySummary, !showFullUserContext {
                            Text(summary)
                                .font(.system(size: 13.5))
                                .textSelection(.enabled)
                        } else {
                            Text(message.rawText)
                                .font(.system(size: showFullUserContext ? 11.5 : 13.5, design: showFullUserContext ? .monospaced : .default))
                                .textSelection(.enabled)
                        }
                        if message.displaySummary != nil {
                            Button(showFullUserContext ? "Hide attached context" : "Show full attached context") {
                                withAnimation(.easeInOut(duration: 0.15)) {
                                    showFullUserContext.toggle()
                                }
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(Color(red: 0.96, green: 0.65, blue: 0.14).opacity(0.9))
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 11)
                    .background(Color.white.opacity(0.085), in: RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.06), lineWidth: 1))
                }
                HStack(spacing: 10) {
                    actionButton(icon: copied ? "checkmark" : "doc.on.doc", label: copied ? "Copied" : "Copy", action: copyText)
                    actionButton(icon: "pencil", label: "Edit", action: onEdit)
                }
                .opacity(isHovered ? 1.0 : 0.0)
            }
            .onHover { isHovered = $0 }
        } else {
            let parsed = ThinkingParser.parse(message.rawText, isStreaming: isStreaming)
            VStack(alignment: .leading, spacing: 8) {
                if let err = message.errorText {
                    Text(err)
                        .font(.system(size: 12.5, design: .monospaced))
                        .foregroundStyle(Color.red.opacity(0.9))
                } else if highlightDrafts && !message.spans.isEmpty {
                    attributedSpansView
                        .textSelection(.enabled)
                        .font(.system(size: 13.5))
                        .lineSpacing(4)
                } else if !message.rawText.isEmpty {
                    if let think = parsed.thinking {
                        ThinkingDisclosureView(
                            content: think,
                            isActive: parsed.isThinkingActive,
                            durationSec: message.thinkingDurationSec
                        )
                    }
                    if !parsed.answer.isEmpty {
                        MarkdownView(source: parsed.answer).equatable()
                    } else if isStreaming && parsed.thinking == nil {
                        pendingStatusView
                    }
                } else if isStreaming {
                    pendingStatusView
                }

                HStack(spacing: 12) {
                    if let tel = message.telemetry {
                        HStack(spacing: 8) {
                            Text(String(format: "%.1f tok/s", tel.decodeTokPerSec))
                            Text("·")
                            Text(String(format: "%.0f%% accept", tel.acceptanceRatePct))
                            Text("·")
                            Text(String(format: "%.2f tok/step", tel.meanTokensPerStep))
                            if message.stopped { Text("· stopped") }
                        }
                        .font(.system(size: 10.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(.secondary.opacity(0.75))
                    } else if message.stopped {
                        Text("stopped")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(.secondary.opacity(0.75))
                    }

                    if !message.rawText.isEmpty {
                        HStack(spacing: 10) {
                            actionButton(icon: copied ? "checkmark" : "doc.on.doc", label: copied ? "Copied" : "Copy", action: copyText)
                            if canRegenerate {
                                actionButton(icon: "arrow.clockwise", label: "Regenerate", action: onRegenerate)
                            }
                        }
                        .opacity(isHovered ? 1.0 : 0.0)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .onHover { isHovered = $0 }
        }
    }

    @ViewBuilder
    private var pendingStatusView: some View {
        switch activePhase {
        case .encodingImage:
            HStack(spacing: 7) {
                ProgressView()
                    .controlSize(.mini)
                Image(systemName: "eye")
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                Text("Encoding image…")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 2)
        case .extractingText:
            HStack(spacing: 7) {
                ProgressView()
                    .controlSize(.mini)
                Image(systemName: "doc.text.viewfinder")
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(Color(red: 0.96, green: 0.65, blue: 0.14))
                Text("Extracting text…")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 2)
        case .waitingFirstToken, .streaming, .idle:
            ProgressView()
                .controlSize(.small)
        }
    }

    private func actionButton(icon: String, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 3) {
                Image(systemName: icon).font(.system(size: 9.5))
                Text(label).font(.system(size: 10.5))
            }
            .foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
    }

    private func copyText() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(message.rawText, forType: .string)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { copied = false }
    }

    private var attributedSpansView: Text {
        message.spans.reduce(Text("")) { acc, span in
            var piece = Text(span.text)
            switch span.origin {
            case .draftAccepted:
                piece = piece.foregroundColor(Color(red: 0.45, green: 0.92, blue: 0.72))
                    .underline(true, color: Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.55))
            case .bonus:
                piece = piece.foregroundColor(Color(red: 0.42, green: 0.88, blue: 0.96))
                    .underline(true, color: Color(red: 0.14, green: 0.82, blue: 0.93).opacity(0.6))
            default:
                piece = piece.foregroundColor(Color.white.opacity(0.92))
            }
            if #available(macOS 26.0, *) {
                return Text("\(acc)\(piece)")
            } else {
                return acc + piece
            }
        }
    }
}


