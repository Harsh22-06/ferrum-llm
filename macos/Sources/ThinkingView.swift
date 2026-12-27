import SwiftUI

struct ParsedAssistantOutput: Equatable {
    let thinking: String?
    let answer: String
    let isThinkingActive: Bool
}

enum ThinkingParser {
    private static let openTag = "<think>"
    private static let closeTag = "</think>"

    static func parse(_ raw: String, isStreaming: Bool) -> ParsedAssistantOutput {
        guard let openRange = raw.range(of: openTag) else {
            return ParsedAssistantOutput(thinking: nil, answer: raw, isThinkingActive: false)
        }

        let prefix = String(raw[..<openRange.lowerBound])
        let afterOpen = raw[openRange.upperBound...]

        if let closeRange = afterOpen.range(of: closeTag) {
            let inner = String(afterOpen[..<closeRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let tail = String(afterOpen[closeRange.upperBound...]).trimmingCharacters(in: .newlines)
            let answer = prefix.isEmpty ? tail : (tail.isEmpty ? prefix : prefix + tail)
            return ParsedAssistantOutput(
                thinking: inner.isEmpty ? nil : inner,
                answer: answer,
                isThinkingActive: false
            )
        }

        // Streaming before `</think>` has closed.
        let partialThink = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
        return ParsedAssistantOutput(
            thinking: partialThink.isEmpty ? nil : partialThink,
            answer: prefix,
            isThinkingActive: isStreaming
        )
    }
}

struct ThinkingDisclosureView: View {
    let content: String
    let isActive: Bool
    let durationSec: Double?

    @State private var isExpanded: Bool
    @State private var startedAt: Date
    @State private var measuredDuration: Double?

    init(content: String, isActive: Bool, durationSec: Double? = nil) {
        self.content = content
        self.isActive = isActive
        self.durationSec = durationSec
        self._isExpanded = State(initialValue: isActive)
        self._startedAt = State(initialValue: Date())
    }

    private var estimatedTokens: Int {
        max(1, content.utf8.count / 4)
    }

    private var effectiveDuration: Double? {
        durationSec ?? measuredDuration
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: {
                withAnimation(.spring(response: 0.26, dampingFraction: 0.88)) {
                    isExpanded.toggle()
                }
            }) {
                HStack(spacing: 7) {
                    if isActive {
                        ProgressView()
                            .controlSize(.mini)
                    } else {
                        Image(systemName: "sparkles")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                    }

                    if isActive {
                        TimelineView(.periodic(from: startedAt, by: 0.1)) { context in
                            let elapsed = max(0, context.date.timeIntervalSince(startedAt))
                            Text("Thinking… \(Self.formatElapsed(elapsed))")
                                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    } else if let dur = effectiveDuration, dur >= 0.05 {
                        Text("Thought for \(Self.formatElapsed(dur)) · ~\(formatTokenCount(estimatedTokens)) tok")
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    } else {
                        Text("Thought process · ~\(formatTokenCount(estimatedTokens)) tok")
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }

                    Spacer()
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(.secondary.opacity(0.8))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                VStack(alignment: .leading, spacing: 0) {
                    Divider().overlay(Color.white.opacity(0.06))
                    Text(content)
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.62))
                        .lineSpacing(3)
                        .textSelection(.enabled)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .clipped()
        .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.08), lineWidth: 1))
        .onChange(of: isActive) { wasActive, nowActive in
            if !wasActive && nowActive {
                startedAt = Date()
                measuredDuration = nil
                withAnimation(.spring(response: 0.26, dampingFraction: 0.88)) {
                    isExpanded = true
                }
            } else if wasActive && !nowActive {
                if measuredDuration == nil {
                    measuredDuration = max(0.1, Date().timeIntervalSince(startedAt))
                }
                withAnimation(.spring(response: 0.28, dampingFraction: 0.88)) {
                    isExpanded = false
                }
            }
        }
    }

    private static func formatElapsed(_ seconds: Double) -> String {
        if seconds < 60 {
            return String(format: "%.1fs", seconds)
        }
        let mins = Int(seconds) / 60
        let rem = Int(seconds) % 60
        return "\(mins)m \(rem)s"
    }
}
