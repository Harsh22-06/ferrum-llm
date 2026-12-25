import AppKit
import Foundation
import UniformTypeIdentifiers

@MainActor
enum ConversationStore {
    private static var storeURL: URL {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSupport.appendingPathComponent("Ferrum", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("conversations.json")
    }

    static func load() -> [Conversation] {
        guard let data = try? Data(contentsOf: storeURL),
              let decoded = try? JSONDecoder().decode([Conversation].self, from: data),
              !decoded.isEmpty else {
            return [Conversation()]
        }
        return decoded
    }

    static func save(_ conversations: [Conversation]) {
        guard let data = try? JSONEncoder().encode(conversations) else { return }
        try? data.write(to: storeURL, options: [.atomic])
    }

    static func exportMarkdown(_ conversation: Conversation) {
        let panel = NSSavePanel()
        panel.title = "Export Conversation"
        let safeTitle = conversation.title
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        panel.nameFieldStringValue = "\(safeTitle.isEmpty ? "chat" : safeTitle).md"
        panel.allowedContentTypes = [UTType(filenameExtension: "md") ?? .plainText]

        guard panel.runModal() == .OK, let url = panel.url else { return }
        var lines: [String] = ["# \(conversation.title)", ""]
        for msg in conversation.messages {
            let role = msg.role == .user ? "User" : "Assistant"
            lines.append("## \(role)")
            lines.append("")
            lines.append(msg.rawText)
            if let t = msg.telemetry {
                lines.append("")
                lines.append(
                    String(
                        format: "_%.1f tok/s · %.0f%% accept · %.2f tok/step_",
                        t.decodeTokPerSec, t.acceptanceRatePct, t.meanTokensPerStep
                    )
                )
            }
            lines.append("")
        }
        try? lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
    }
}
