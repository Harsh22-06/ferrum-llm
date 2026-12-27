import AppKit
import SwiftUI

struct MarkdownView: View, Equatable {
    let source: String

    static func == (lhs: MarkdownView, rhs: MarkdownView) -> Bool {
        lhs.source == rhs.source
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(MarkdownBlock.parse(source)) { block in
                switch block {
                case .prose(_, let text):
                    ProseLinesView(text: text).equatable()
                case .code(_, let lang, let code):
                    RichCodeBlockView(language: lang, code: code).equatable()
                case .table(_, let headers, let alignments, let rows):
                    MarkdownTableView(headers: headers, alignments: alignments, rows: rows).equatable()
                case .rule:
                    Rectangle()
                        .fill(Color.white.opacity(0.12))
                        .frame(height: 1)
                        .padding(.vertical, 4)
                case .thinking(_, let text, let isClosed):
                    ThinkingBlockView(text: text, isClosed: isClosed)
                }
            }
        }
        .textSelection(.enabled)
    }
}

private struct InlineMarkdownHelper {
    static func render(_ input: String, fontSize: CGFloat = 13.5, baseColor: Color = .white.opacity(0.92)) -> Text {
        guard var attr = try? AttributedString(
            markdown: input,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) else {
            return Text(input)
                .font(.system(size: fontSize))
                .foregroundColor(baseColor)
        }

        // Default base styling before overriding inline code / links / emphasis.
        for run in attr.runs {
            let range = run.range
            if let intent = run.inlinePresentationIntent, intent.contains(.code) {
                attr[range].font = .system(size: max(11.5, fontSize - 1.0), design: .monospaced)
                attr[range].foregroundColor = Color(red: 0.992, green: 0.878, blue: 0.467) // #FDE077
                attr[range].backgroundColor = Color.white.opacity(0.09)
            } else if run.link != nil {
                attr[range].foregroundColor = Color(red: 0.38, green: 0.84, blue: 0.98)
            } else if run.foregroundColor == nil {
                attr[range].foregroundColor = baseColor
            }
        }

        return Text(attr)
    }
}

private struct ProseLinesView: View, Equatable {
    let text: String

    static func == (lhs: ProseLinesView, rhs: ProseLinesView) -> Bool {
        lhs.text == rhs.text
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Array(text.components(separatedBy: "\n").enumerated()), id: \.offset) { _, rawLine in
                ProseLineRow(raw: rawLine).equatable()
            }
        }
    }
}

private struct ProseLineRow: View, Equatable {
    let raw: String

    static func == (lhs: ProseLineRow, rhs: ProseLineRow) -> Bool {
        lhs.raw == rhs.raw
    }

    var body: some View {
        let leadingSpaces = raw.prefix(while: { $0 == " " }).count
        let tabSpaces = raw.prefix(while: { $0 == "\t" }).count * 2
        let indentLevel = min(3, (leadingSpaces + tabSpaces) / 2)
        let indentPad = CGFloat(indentLevel) * 16
        let trimmed = raw.trimmingCharacters(in: .whitespaces)

        if trimmed.isEmpty {
            Spacer().frame(height: 2)
        } else if trimmed.hasPrefix("#### ") {
            InlineMarkdownHelper.render(String(trimmed.dropFirst(5)), fontSize: 13, baseColor: .white.opacity(0.94))
                .font(.system(size: 13, weight: .semibold))
                .padding(.top, 4)
        } else if trimmed.hasPrefix("### ") {
            InlineMarkdownHelper.render(String(trimmed.dropFirst(4)), fontSize: 14, baseColor: .white.opacity(0.95))
                .font(.system(size: 14, weight: .semibold))
                .padding(.top, 5)
        } else if trimmed.hasPrefix("## ") {
            InlineMarkdownHelper.render(String(trimmed.dropFirst(3)), fontSize: 15.5, baseColor: .white.opacity(0.97))
                .font(.system(size: 15.5, weight: .semibold))
                .padding(.top, 6)
        } else if trimmed.hasPrefix("# ") {
            InlineMarkdownHelper.render(String(trimmed.dropFirst(2)), fontSize: 17.5, baseColor: .white.opacity(0.98))
                .font(.system(size: 17.5, weight: .bold))
                .padding(.top, 7)
        } else if trimmed.hasPrefix("> ") || trimmed == ">" {
            let quoteText = trimmed == ">" ? "" : String(trimmed.dropFirst(2))
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(Color.white.opacity(0.28))
                    .frame(width: 3)
                InlineMarkdownHelper.render(quoteText, fontSize: 13, baseColor: .white.opacity(0.76))
                    .font(.system(size: 13))
                    .lineSpacing(3.5)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 6))
            .fixedSize(horizontal: false, vertical: true)
        } else if let bulletRest = parseBullet(trimmed) {
            HStack(alignment: .top, spacing: 8) {
                Text(bulletGlyph(for: indentLevel))
                    .font(.system(size: indentLevel == 0 ? 13 : 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .frame(width: 10, alignment: .center)
                InlineMarkdownHelper.render(bulletRest, fontSize: 13.5)
                    .font(.system(size: 13.5))
                    .lineSpacing(3.5)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.leading, indentPad)
        } else if let (prefix, rest) = parseNumberedList(trimmed) {
            HStack(alignment: .top, spacing: 7) {
                Text(prefix)
                    .font(.system(size: 12.5, design: .monospaced))
                    .foregroundStyle(.secondary)
                InlineMarkdownHelper.render(rest, fontSize: 13.5)
                    .font(.system(size: 13.5))
                    .lineSpacing(3.5)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.leading, indentPad)
        } else {
            InlineMarkdownHelper.render(raw, fontSize: 13.5)
                .font(.system(size: 13.5))
                .lineSpacing(4)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func bulletGlyph(for level: Int) -> String {
        switch level {
        case 0: return "•"
        case 1: return "◦"
        default: return "▪"
        }
    }

    private func parseBullet(_ line: String) -> String? {
        if line.hasPrefix("- ") || line.hasPrefix("* ") || line.hasPrefix("+ ") {
            return String(line.dropFirst(2))
        }
        return nil
    }

    private func parseNumberedList(_ line: String) -> (String, String)? {
        guard let dotIdx = line.firstIndex(of: ".") else { return nil }
        let numPart = line[..<dotIdx]
        guard !numPart.isEmpty, numPart.count <= 3, numPart.allSatisfy(\.isNumber) else {
            return nil
        }
        let afterDot = line.index(after: dotIdx)
        guard afterDot < line.endIndex, line[afterDot] == " " else { return nil }
        let restStart = line.index(after: afterDot)
        return ("\(numPart).", String(line[restStart...]))
    }
}

private struct MarkdownTableView: View, Equatable {
    let headers: [String]
    let alignments: [TableAlignment]
    let rows: [[String]]

    static func == (lhs: MarkdownTableView, rhs: MarkdownTableView) -> Bool {
        lhs.headers == rhs.headers &&
            lhs.alignments == rhs.alignments &&
            lhs.rows == rhs.rows
    }

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
                GridRow {
                    ForEach(Array(headers.enumerated()), id: \.offset) { col, header in
                        cellView(header, col: col, isHeader: true)
                    }
                }
                .background(Color.white.opacity(0.06))

                ForEach(Array(rows.enumerated()), id: \.offset) { rIdx, row in
                    Rectangle()
                        .fill(Color.white.opacity(0.08))
                        .frame(height: 1)
                        .gridCellUnsizedAxes(.horizontal)
                    GridRow {
                        ForEach(Array(row.enumerated()), id: \.offset) { col, cell in
                            cellView(cell, col: col, isHeader: false)
                        }
                    }
                    .background(rIdx % 2 == 1 ? Color.white.opacity(0.02) : Color.clear)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.1), lineWidth: 1))
        }
    }

    private func cellView(_ text: String, col: Int, isHeader: Bool) -> some View {
        let align = col < alignments.count ? alignments[col] : .leading
        let frameAlign: Alignment = {
            switch align {
            case .leading: return .leading
            case .center: return .center
            case .trailing: return .trailing
            }
        }()
        return InlineMarkdownHelper.render(
            text,
            fontSize: isHeader ? 12 : 12.5,
            baseColor: isHeader ? .white.opacity(0.92) : .white.opacity(0.84)
        )
        .font(.system(size: isHeader ? 12 : 12.5, weight: isHeader ? .semibold : .regular))
        .padding(.horizontal, 12)
        .padding(.vertical, isHeader ? 8 : 7)
        .frame(maxWidth: .infinity, alignment: frameAlign)
    }
}

private struct ThinkingBlockView: View {
    let text: String
    let isClosed: Bool
    @State private var expanded = false

    var body: some View {
        let showContent = !isClosed || expanded
        VStack(alignment: .leading, spacing: 6) {
            Button(action: {
                withAnimation(.easeInOut(duration: 0.15)) {
                    expanded.toggle()
                }
            }) {
                HStack(spacing: 6) {
                    Image(systemName: showContent ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9.5, weight: .semibold))
                    Text(isClosed ? "Thought process" : "Thinking…")
                        .font(.system(size: 11.5, weight: .medium))
                }
                .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)

            if showContent && !text.isEmpty {
                Text(text)
                    .font(.system(size: 12))
                    .foregroundStyle(.white.opacity(0.58))
                    .lineSpacing(3)
                    .padding(.leading, 10)
                    .overlay(
                        Rectangle()
                            .fill(Color.white.opacity(0.14))
                            .frame(width: 2),
                        alignment: .leading
                    )
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(Color.white.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
    }
}

struct RichCodeBlockView: View, Equatable {
    let language: String
    let code: String
    @State private var copied = false

    static func == (lhs: RichCodeBlockView, rhs: RichCodeBlockView) -> Bool {
        lhs.language == rhs.language && lhs.code == rhs.code
    }

    private var lineCount: Int {
        code.isEmpty ? 0 : code.components(separatedBy: "\n").count
    }

    private var displayLang: String {
        SyntaxHighlighter.displayLanguage(language)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text(displayLang)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.84))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 4))
                if lineCount > 0 {
                    Text("\(lineCount) \(lineCount == 1 ? "line" : "lines")")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary.opacity(0.7))
                }
                Spacer()
                Button(action: copy) {
                    HStack(spacing: 4) {
                        Image(systemName: copied ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 9.5))
                        Text(copied ? "Copied" : "Copy")
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    .foregroundStyle(copied ? Color(red: 0.28, green: 0.85, blue: 0.62) : .secondary)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(Color.white.opacity(0.05))

            ScrollView(.horizontal, showsIndicators: false) {
                Text(SyntaxHighlighter.highlight(code: code, language: language))
                    .font(.system(size: 12.5, design: .monospaced))
                    .lineSpacing(3)
                    .textSelection(.enabled)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(Color(red: 0.03, green: 0.035, blue: 0.048), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.09), lineWidth: 1))
    }

    private func copy() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(code, forType: .string)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
            copied = false
        }
    }
}
