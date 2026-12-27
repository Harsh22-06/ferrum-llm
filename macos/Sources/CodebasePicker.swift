import Foundation
import SwiftUI

struct IndexedFile: Identifiable, Equatable {
    var id: String { relativePath }
    let relativePath: String
    let content: String
    let byteCount: Int
    let estimatedTokens: Int
    var isSelected: Bool

    var fileExtension: String {
        let ext = (relativePath as NSString).pathExtension.lowercased()
        if !ext.isEmpty { return ext }
        return (relativePath as NSString).lastPathComponent.lowercased()
    }
}

struct AttachedCodebase: Identifiable, Equatable {
    let id = UUID()
    let rootName: String
    let rootURL: URL
    var files: [IndexedFile]

    var selectedFiles: [IndexedFile] {
        files.filter(\.isSelected)
    }

    var totalTokens: Int {
        selectedFiles.reduce(0) { $0 + $1.estimatedTokens }
    }

    var totalBytes: Int {
        selectedFiles.reduce(0) { $0 + $1.byteCount }
    }

    func treeSummary() -> String {
        let paths = selectedFiles.map(\.relativePath).sorted()
        guard !paths.isEmpty else { return "(no files selected)" }
        return paths.map { "  - \($0)" }.joined(separator: "\n")
    }

    func formattedPromptBlock() -> String {
        let chosen = selectedFiles.sorted { $0.relativePath < $1.relativePath }
        guard !chosen.isEmpty else { return "" }
        var sections: [String] = []
        sections.append("Repository `\(rootName)` (\(chosen.count) files):\n\(treeSummary())")
        for file in chosen {
            let lang = file.fileExtension
            sections.append("File `\(file.relativePath)`:\n```\(lang)\n\(file.content)\n```")
        }
        return sections.joined(separator: "\n\n")
    }

    func summaryHeader() -> String {
        let count = selectedFiles.count
        let tokLabel = formatTokenCount(totalTokens)
        return "Folder `\(rootName)` · \(count) file\(count == 1 ? "" : "s") · ~\(tokLabel) tok"
    }
}

func formatTokenCount(_ tokens: Int) -> String {
    if tokens >= 1000 {
        return String(format: "%.1fk", Double(tokens) / 1000.0)
    }
    return "\(tokens)"
}

enum CodebaseIndexer {
    private static let maxFileBytes = 200 * 1024
    private static let maxIndexedFiles = 200

    private static let ignoredDirNames: Set<String> = [
        ".git", "node_modules", "target", "build", "dist", ".build",
        "__pycache__", ".venv", "venv", ".next", ".nuxt", "DerivedData",
        "Pods", "models", ".cache", "coverage", ".idea", ".vscode",
    ]

    private static let ignoredDirSuffixes: [String] = [
        ".app", ".xcarchive", ".framework", ".xcodeproj", ".xcworkspace",
    ]

    private static let allowedExtensions: Set<String> = [
        "rs", "swift", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs",
        "c", "h", "cc", "cpp", "hpp", "m", "mm", "metal",
        "go", "java", "kt", "rb", "sh", "zsh",
        "toml", "yaml", "yml", "json", "md", "sql",
        "html", "css", "scss", "xml", "plist", "txt",
    ]

    private static let allowedFilenames: Set<String> = [
        "makefile", "dockerfile", "cmakelists.txt", "cargo.toml",
        "package.swift", "readme", "package.json",
    ]

    static func defaultTokenBudget(for contextLength: Int) -> Int {
        max(1024, Int(Double(contextLength) * 0.55))
    }

    static func index(folderURL: URL, tokenBudget: Int) -> AttachedCodebase {
        let fm = FileManager.default
        let resolvedRoot = folderURL.standardizedFileURL
        let rootName = resolvedRoot.lastPathComponent.isEmpty ? "project" : resolvedRoot.lastPathComponent
        let rootPath = resolvedRoot.path.hasSuffix("/") ? resolvedRoot.path : resolvedRoot.path + "/"

        var indexed: [IndexedFile] = []
        guard let enumerator = fm.enumerator(
            at: resolvedRoot,
            includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey, .fileSizeKey],
            options: [.skipsPackageDescendants]
        ) else {
            return AttachedCodebase(rootName: rootName, rootURL: resolvedRoot, files: [])
        }

        for case let fileURL as URL in enumerator {
            if indexed.count >= maxIndexedFiles { break }
            let name = fileURL.lastPathComponent

            let values = try? fileURL.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey, .fileSizeKey])
            if values?.isDirectory == true {
                if ignoredDirNames.contains(name) || ignoredDirSuffixes.contains(where: { name.hasSuffix($0) }) {
                    enumerator.skipDescendants()
                }
                continue
            }

            guard values?.isRegularFile == true else { continue }
            if let size = values?.fileSize, size > maxFileBytes || size == 0 {
                continue
            }

            let ext = fileURL.pathExtension.lowercased()
            let lowerName = name.lowercased()
            guard allowedExtensions.contains(ext) || allowedFilenames.contains(lowerName) else {
                continue
            }

            guard let data = try? Data(contentsOf: fileURL),
                  data.count <= maxFileBytes,
                  !data.contains(0),
                  let text = String(data: data, encoding: .utf8) else {
                continue
            }

            let fullPath = fileURL.standardizedFileURL.path
            let rel = fullPath.hasPrefix(rootPath) ? String(fullPath.dropFirst(rootPath.count)) : name
            let estTokens = max(1, data.count / 4)

            indexed.append(
                IndexedFile(
                    relativePath: rel,
                    content: text,
                    byteCount: data.count,
                    estimatedTokens: estTokens,
                    isSelected: false
                )
            )
        }

        // Sort deterministically by shallow path depth first, then alphabetically.
        indexed.sort { a, b in
            let depthA = a.relativePath.filter { $0 == "/" }.count
            let depthB = b.relativePath.filter { $0 == "/" }.count
            if depthA != depthB { return depthA < depthB }
            return a.relativePath.localizedCaseInsensitiveCompare(b.relativePath) == .orderedAscending
        }

        // Greedily auto-select files within the token budget.
        var used = 0
        for i in indexed.indices {
            if used + indexed[i].estimatedTokens <= tokenBudget {
                indexed[i].isSelected = true
                used += indexed[i].estimatedTokens
            }
        }

        return AttachedCodebase(rootName: rootName, rootURL: resolvedRoot, files: indexed)
    }
}

struct CodebaseSheet: View {
    @State var codebase: AttachedCodebase
    let contextLength: Int
    let onBumpContext: (Int) -> Void
    let onAttach: (AttachedCodebase) -> Void
    let onCancel: () -> Void

    @State private var filterText = ""

    private var filteredIndices: [Int] {
        let q = filterText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return Array(codebase.files.indices) }
        return codebase.files.indices.filter {
            codebase.files[$0].relativePath.lowercased().contains(q)
        }
    }

    private var usageRatio: Double {
        guard contextLength > 0 else { return 0 }
        return min(1.0, Double(codebase.totalTokens) / Double(contextLength))
    }

    private var suggestedContext: Int? {
        if codebase.totalTokens <= Int(Double(contextLength) * 0.75) { return nil }
        if contextLength < 8192 { return 8192 }
        if contextLength < 16384 { return 16384 }
        return nil
    }

    private var budgetColor: Color {
        let rawRatio = contextLength > 0 ? Double(codebase.totalTokens) / Double(contextLength) : 0
        if rawRatio > 0.90 { return Color(red: 0.96, green: 0.36, blue: 0.36) }
        if rawRatio > 0.75 { return Color(red: 0.96, green: 0.65, blue: 0.14) }
        return Color(red: 0.16, green: 0.78, blue: 0.56)
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "folder.fill")
                    .font(.system(size: 14))
                    .foregroundStyle(Color(red: 0.96, green: 0.65, blue: 0.14))
                VStack(alignment: .leading, spacing: 1) {
                    Text(codebase.rootName)
                        .font(.system(size: 14, weight: .semibold))
                    Text("\(codebase.files.count) indexable text/code files")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Cancel", action: onCancel)
                    .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)

            Divider().overlay(Color.white.opacity(0.08))

            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    TextField("Filter files…", text: $filterText)
                        .textFieldStyle(.roundedBorder)
                    Button("Fit Budget") { fitToBudget() }
                        .controlSize(.small)
                    Button("All") { setAll(true) }
                        .controlSize(.small)
                    Button("None") { setAll(false) }
                        .controlSize(.small)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Context budget: ~\(formatTokenCount(codebase.totalTokens)) / \(formatTokenCount(contextLength)) tokens")
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(usageRatio > 0.75 ? budgetColor : .secondary)
                        Spacer()
                        if let nextCtx = suggestedContext {
                            Button("Bump ctx to \(nextCtx)") {
                                onBumpContext(nextCtx)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                            .tint(Color(red: 0.96, green: 0.65, blue: 0.14))
                        }
                    }
                    ProgressView(value: usageRatio)
                        .tint(budgetColor)
                        .controlSize(.small)
                }
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 10)

            Divider().overlay(Color.white.opacity(0.08))

            if codebase.files.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "doc.questionmark")
                        .font(.system(size: 26))
                        .foregroundStyle(.secondary)
                    Text("No supported text or code files found (max 200 KB each).")
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 2) {
                        ForEach(filteredIndices, id: \.self) { idx in
                            let file = codebase.files[idx]
                            HStack(spacing: 10) {
                                Toggle("", isOn: $codebase.files[idx].isSelected)
                                    .toggleStyle(.checkbox)
                                    .labelsHidden()
                                Text(file.relativePath)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .foregroundStyle(file.isSelected ? .primary : .secondary)
                                Spacer()
                                Text(file.fileExtension)
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 4))
                                Text("~\(formatTokenCount(file.estimatedTokens))")
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundStyle(.secondary)
                                    .frame(width: 48, alignment: .trailing)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 5)
                            .contentShape(Rectangle())
                            .onTapGesture {
                                codebase.files[idx].isSelected.toggle()
                            }
                        }
                    }
                    .padding(.vertical, 6)
                }
            }

            Divider().overlay(Color.white.opacity(0.08))

            HStack {
                Text("Attached code also primes the Suffix Automaton for faster drafting.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                Spacer()
                let count = codebase.selectedFiles.count
                Button("Attach \(count) File\(count == 1 ? "" : "s")") {
                    onAttach(codebase)
                }
                .buttonStyle(.borderedProminent)
                .disabled(count == 0)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
        }
        .frame(width: 640, height: 480)
        .background(Color(red: 0.06, green: 0.068, blue: 0.088))
    }

    private func setAll(_ value: Bool) {
        for i in filteredIndices {
            codebase.files[i].isSelected = value
        }
    }

    private func fitToBudget() {
        let budget = CodebaseIndexer.defaultTokenBudget(for: contextLength)
        var used = 0
        for i in codebase.files.indices {
            if used + codebase.files[i].estimatedTokens <= budget {
                codebase.files[i].isSelected = true
                used += codebase.files[i].estimatedTokens
            } else {
                codebase.files[i].isSelected = false
            }
        }
    }
}
