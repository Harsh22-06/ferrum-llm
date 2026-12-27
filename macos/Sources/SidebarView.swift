import SwiftUI

struct SidebarView: View {
    @ObservedObject var client: EngineClient
    let onOpenHub: () -> Void
    @State private var searchText = ""
    @State private var renamingConv: Conversation?
    @State private var renameDraft = ""

    private var filteredConversations: [Conversation] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return client.conversations }
        return client.conversations.filter {
            $0.title.lowercased().contains(q)
                || $0.messages.contains { $0.rawText.lowercased().contains(q) }
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            Button(action: { client.newConversation() }) {
                HStack(spacing: 7) {
                    Image(systemName: "plus")
                        .font(.system(size: 11, weight: .semibold))
                    Text("New Chat")
                        .font(.system(size: 12.5, weight: .medium))
                    Spacer()
                    Text("⇧⌘N")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary.opacity(0.75))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.white.opacity(0.08), lineWidth: 1))
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 12)
            .padding(.top, 10)
            .padding(.bottom, 12)

            List {
                Section("Models") {
                    if client.models.isEmpty {
                        Text("No GGUF models found")
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(client.models) { model in
                            Button(action: { client.switchModel(to: model) }) {
                                HStack(spacing: 8) {
                                    if model.path == client.selectedModelPath, case .starting = client.status {
                                        ProgressView()
                                            .controlSize(.mini)
                                            .scaleEffect(0.65)
                                            .frame(width: 8, height: 8)
                                    } else {
                                        Circle()
                                            .fill(statusColor(for: model))
                                            .frame(width: 6, height: 6)
                                    }
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(model.shortName)
                                            .font(.system(size: 11.5, weight: model.path == client.selectedModelPath ? .semibold : .regular))
                                            .lineLimit(1)
                                            .truncationMode(.middle)
                                        Text(model.formattedSize)
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer(minLength: 4)
                                    capabilityBadges(for: model)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .padding(.vertical, 2)
                        }
                    }

                    Button(action: { client.addModelFromPanel() }) {
                        Label("Open GGUF…", systemImage: "folder")
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .padding(.vertical, 2)

                    Button(action: onOpenHub) {
                        Label("Download Models…", systemImage: "arrow.down.circle")
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .padding(.vertical, 2)
                }

                Section("Chats") {
                    TextField("Filter chats…", text: $searchText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11.5))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 6))
                        .padding(.vertical, 2)

                    ForEach(filteredConversations) { conv in
                        Button(action: {
                            client.activeConversationID = conv.id
                            client.sparkHistory = []
                        }) {
                            HStack(spacing: 6) {
                                Text(conv.title)
                                    .font(.system(size: 12, weight: conv.id == client.activeConversationID ? .semibold : .regular))
                                    .lineLimit(1)
                                    .truncationMode(.tail)
                                Spacer()
                            }
                            .padding(.horizontal, 6)
                            .padding(.vertical, 4)
                            .background(
                                conv.id == client.activeConversationID
                                    ? Color.white.opacity(0.08)
                                    : Color.clear,
                                in: RoundedRectangle(cornerRadius: 6)
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .contextMenu {
                            Button("Rename…") {
                                renameDraft = conv.title
                                renamingConv = conv
                            }
                            Button("Export Markdown…") {
                                ConversationStore.exportMarkdown(conv)
                            }
                            Divider()
                            Button("Delete", role: .destructive) {
                                client.deleteConversation(conv)
                            }
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)
        }
        .background(Color(red: 0.06, green: 0.07, blue: 0.09))
        .alert("Rename Chat", isPresented: Binding(
            get: { renamingConv != nil },
            set: { if !$0 { renamingConv = nil } }
        )) {
            TextField("Chat title", text: $renameDraft)
            Button("Cancel", role: .cancel) { renamingConv = nil }
            Button("Save") {
                if let conv = renamingConv {
                    client.renameConversation(conv, title: renameDraft)
                }
                renamingConv = nil
            }
        }
    }

    @ViewBuilder
    private func capabilityBadges(for model: LocalModel) -> some View {
        let isActiveVision = model.path == client.selectedModelPath && client.health?.visionEnabled == true
        let showVision = model.hasVision || isActiveVision
        HStack(spacing: 4) {
            if showVision {
                Image(systemName: "eye")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                    .help("Supports native images (SigLIP vision)")
            }
            if model.supportsThinking {
                Image(systemName: "brain")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(Color(red: 0.68, green: 0.62, blue: 0.98))
                    .help("Supports reasoning / thinking mode")
            }
            if model.isCodeModel {
                Image(systemName: "chevron.left.forwardslash.chevron.right")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(Color(red: 0.38, green: 0.78, blue: 0.98))
                    .help("Code-specialized model")
            }
        }
    }

    private func statusColor(for model: LocalModel) -> Color {
        guard model.path == client.selectedModelPath else {
            return Color.white.opacity(0.16)
        }
        switch client.status {
        case .ready: return Color(red: 0.16, green: 0.78, blue: 0.56)
        case .starting: return Color(red: 0.96, green: 0.65, blue: 0.14)
        case .failed: return Color.red
        case .idle: return Color.gray
        }
    }
}
