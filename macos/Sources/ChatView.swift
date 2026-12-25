import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ChatView: View {
    @ObservedObject var client: EngineClient
    @Binding var draftText: String
    @Binding var attachments: [AttachedFile]
    @State private var isDropTargeted = false

    private var canSend: Bool {
        client.status == .ready && !client.isGenerating &&
            (!draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachments.isEmpty)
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
                        Text("Drop text or code files")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(.white.opacity(0.9))
                    )
                    .padding(16)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers)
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
                        MessageRow(
                            message: msg,
                            highlightDrafts: client.settings.highlightDrafts,
                            isStreaming: client.isGenerating && isLast,
                            canRegenerate: isLast && msg.role == .assistant && !client.isGenerating && client.status == .ready,
                            onRegenerate: { client.regenerateLastAssistant() },
                            onEdit: {
                                if let edited = client.editMessage(id: msg.id) {
                                    draftText = edited
                                }
                            }
                        )
                        .id(msg.id)
                    }
                    Color.clear.frame(height: 8).id("bottom")
                }
                .frame(maxWidth: 760)
                .padding(.horizontal, 28)
                .padding(.top, 20)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: client.activeConversation.messages.last?.rawText) {
                withAnimation(.easeOut(duration: 0.12)) {
                    proxy.scrollTo("bottom", anchor: .bottom)
                }
            }
        }
    }

    private var composerBar: some View {
        VStack(spacing: 8) {
            if !attachments.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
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

            HStack(alignment: .bottom, spacing: 8) {
                Button(action: pickFiles) {
                    Image(systemName: "paperclip")
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.plain)
                .help("Attach file")

                TextField("Message", text: $draftText, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13.5))
                    .lineLimit(1...8)
                    .padding(.vertical, 5)
                    .onSubmit {
                        if canSend {
                            send()
                        }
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
                    .help("Stop generation")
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
        draftText = ""
        attachments = []
        client.sendMessage(text: text, attachments: files)
    }

    private func pickFiles() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        loadURLs(panel.urls)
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
        for url in urls {
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                  let size = attrs[.size] as? Int,
                  size <= 512 * 1024,
                  let text = try? String(contentsOf: url, encoding: .utf8) else {
                continue
            }
            attachments.append(AttachedFile(name: url.lastPathComponent, content: text))
        }
    }
}

private struct MessageRow: View {
    let message: ChatMessage
    let highlightDrafts: Bool
    let isStreaming: Bool
    let canRegenerate: Bool
    let onRegenerate: () -> Void
    let onEdit: () -> Void

    @State private var isHovered = false
    @State private var copied = false

    var body: some View {
        if message.role == .user {
            VStack(alignment: .trailing, spacing: 4) {
                HStack {
                    Spacer(minLength: 80)
                    Text(message.rawText)
                        .font(.system(size: 13.5))
                        .textSelection(.enabled)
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
                    MarkdownView(source: message.rawText)
                } else if isStreaming {
                    ProgressView()
                        .controlSize(.small)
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


