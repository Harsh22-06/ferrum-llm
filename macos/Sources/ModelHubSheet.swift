import Foundation
import SwiftUI

struct RecommendedModel: Identifiable {
    var id: String { filename }
    let title: String
    let arch: String
    let quant: String
    let sizeLabel: String
    let filename: String
    let url: String
}

private let recommendedCatalog: [RecommendedModel] = [
    RecommendedModel(
        title: "Qwen2.5-0.5B-Instruct",
        arch: "qwen2",
        quant: "Q4_0",
        sizeLabel: "409 MB",
        filename: "qwen2.5-0.5b-instruct-q4_0.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf"
    ),
    RecommendedModel(
        title: "Qwen3-0.6B",
        arch: "qwen3",
        quant: "Q8_0",
        sizeLabel: "610 MB",
        filename: "qwen3-0.6b-q8_0.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
    ),
    RecommendedModel(
        title: "Llama-3.2-1B-Instruct",
        arch: "llama",
        quant: "Q4_K_M",
        sizeLabel: "770 MB",
        filename: "llama-3.2-1b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    ),
    RecommendedModel(
        title: "Gemma-3-1B-IT",
        arch: "gemma3",
        quant: "Q4_K_M",
        sizeLabel: "770 MB",
        filename: "gemma-3-1b-it-q4_k_m.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf"
    ),
    RecommendedModel(
        title: "Gemma-3-4B-IT",
        arch: "gemma3",
        quant: "Q4_K_M",
        sizeLabel: "2.4 GB",
        filename: "gemma-3-4b-it-q4_k_m.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf"
    ),
    RecommendedModel(
        title: "Qwen2.5-Coder-3B-Instruct",
        arch: "qwen2",
        quant: "Q4_K_M",
        sizeLabel: "2.0 GB",
        filename: "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    ),
    RecommendedModel(
        title: "Qwen3-4B",
        arch: "qwen3",
        quant: "Q4_K_M",
        sizeLabel: "2.5 GB",
        filename: "qwen3-4b-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
    ),
    RecommendedModel(
        title: "Qwen2.5-Coder-7B-Instruct",
        arch: "qwen2",
        quant: "Q4_K_M",
        sizeLabel: "4.7 GB",
        filename: "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    ),
]

struct HFRepo: Identifiable, Decodable {
    let id: String
    let downloads: Int?
}

struct HFFileEntry: Identifiable, Decodable {
    var id: String { path }
    let path: String
    let size: Int64?

    var formattedSize: String {
        guard let size else { return "—" }
        return ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
    }
}

@MainActor
final class ModelDownloader: ObservableObject {
    @Published var activeFilename: String?
    @Published var progress: Double = 0
    @Published var bytesReceived: Int64 = 0
    @Published var totalBytes: Int64 = 0
    @Published var speedMBps: Double = 0
    @Published var errorMessage: String?

    private var downloadTask: Task<Void, Never>?

    var isDownloading: Bool { activeFilename != nil }

    func download(url urlString: String, filename: String, to modelsDir: URL, onComplete: @escaping () -> Void) {
        guard let url = URL(string: urlString), !isDownloading else { return }
        try? FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)

        let cleanName = filename.lowercased().hasSuffix(".gguf") ? filename : "\(filename).gguf"
        let finalURL = modelsDir.appendingPathComponent(cleanName)
        let partURL = modelsDir.appendingPathComponent("\(cleanName).part")

        activeFilename = cleanName
        progress = 0
        bytesReceived = 0
        totalBytes = 0
        speedMBps = 0
        errorMessage = nil

        downloadTask = Task { [weak self] in
            guard let self else { return }
            do {
                let (bytes, response) = try await URLSession.shared.bytes(from: url)
                guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                    throw URLError(.badServerResponse)
                }
                let expected = response.expectedContentLength > 0 ? response.expectedContentLength : 0
                self.totalBytes = expected

                FileManager.default.createFile(atPath: partURL.path, contents: nil)
                let handle = try FileHandle(forWritingTo: partURL)
                defer { try? handle.close() }

                var buffer = Data()
                buffer.reserveCapacity(1024 * 1024)
                var received: Int64 = 0
                let startTime = Date()
                var lastUIUpdate = Date.distantPast

                for try await byte in bytes {
                    if Task.isCancelled {
                        try? handle.close()
                        try? FileManager.default.removeItem(at: partURL)
                        self.resetState()
                        return
                    }
                    buffer.append(byte)
                    if buffer.count >= 1024 * 1024 {
                        try handle.write(contentsOf: buffer)
                        received += Int64(buffer.count)
                        buffer.removeAll(keepingCapacity: true)

                        let now = Date()
                        if now.timeIntervalSince(lastUIUpdate) > 0.15 {
                            self.bytesReceived = received
                            if expected > 0 { self.progress = Double(received) / Double(expected) }
                            let elapsed = max(0.05, now.timeIntervalSince(startTime))
                            self.speedMBps = (Double(received) / 1_048_576.0) / elapsed
                            lastUIUpdate = now
                        }
                    }
                }
                if !buffer.isEmpty {
                    try handle.write(contentsOf: buffer)
                    received += Int64(buffer.count)
                }
                try handle.close()

                if FileManager.default.fileExists(atPath: finalURL.path) {
                    try FileManager.default.removeItem(at: finalURL)
                }
                try FileManager.default.moveItem(at: partURL, to: finalURL)

                self.resetState()
                onComplete()
            } catch {
                try? FileManager.default.removeItem(at: partURL)
                self.errorMessage = Task.isCancelled ? nil : error.localizedDescription
                self.resetState()
            }
        }
    }

    func cancel() {
        downloadTask?.cancel()
        downloadTask = nil
    }

    private func resetState() {
        activeFilename = nil
        progress = 0
        bytesReceived = 0
        totalBytes = 0
        speedMBps = 0
    }
}

struct ModelHubSheet: View {
    @ObservedObject var client: EngineClient
    @ObservedObject var downloader: ModelDownloader
    @Environment(\.dismiss) private var dismiss

    @State private var tab = 0
    @State private var searchQuery = "qwen3 gguf"
    @State private var searchResults: [HFRepo] = []
    @State private var selectedRepo: HFRepo?
    @State private var repoFiles: [HFFileEntry] = []
    @State private var isSearching = false
    @State private var searchError: String?
    @State private var directURL = ""

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Model Hub")
                    .font(.system(size: 14, weight: .semibold))
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)

            Divider().overlay(Color.white.opacity(0.08))

            Picker("", selection: $tab) {
                Text("Recommended").tag(0)
                Text("Hugging Face").tag(1)
                Text("Direct URL").tag(2)
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, 18)
            .padding(.vertical, 10)

            Group {
                if tab == 0 {
                    recommendedView
                } else if tab == 1 {
                    huggingFaceView
                } else {
                    directURLView
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if downloader.isDownloading || downloader.errorMessage != nil {
                Divider().overlay(Color.white.opacity(0.08))
                downloadFooter
            }
        }
        .frame(width: 640, height: 480)
        .background(Color(red: 0.06, green: 0.068, blue: 0.088))
    }

    private var recommendedView: some View {
        ScrollView {
            VStack(spacing: 8) {
                ForEach(recommendedCatalog) { item in
                    let existing = client.models.first { $0.name.lowercased() == item.filename.lowercased() }
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.title)
                                .font(.system(size: 13, weight: .medium))
                            HStack(spacing: 6) {
                                tagPill(item.arch)
                                tagPill(item.quant)
                                Text(item.sizeLabel)
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        if let existing {
                            Button("Load") {
                                client.switchModel(to: existing)
                                dismiss()
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        } else {
                            Button("Download") {
                                downloader.download(
                                    url: item.url,
                                    filename: item.filename,
                                    to: client.modelsDirectory
                                ) {
                                    client.discoverModels()
                                }
                            }
                            .disabled(downloader.isDownloading)
                            .controlSize(.small)
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
                }
            }
            .padding(18)
        }
    }

    private var huggingFaceView: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                TextField("Search GGUF repositories…", text: $searchQuery)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { Task { await runHFSearch() } }
                Button("Search") {
                    Task { await runHFSearch() }
                }
                .disabled(isSearching)
            }
            .padding(.horizontal, 18)
            .padding(.bottom, 10)

            if let searchError {
                Text(searchError)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.red)
                    .padding(.horizontal, 18)
                    .padding(.bottom, 6)
            }

            HStack(spacing: 0) {
                List(searchResults, selection: Binding(
                    get: { selectedRepo?.id },
                    set: { newID in
                        if let repo = searchResults.first(where: { $0.id == newID }) {
                            selectedRepo = repo
                            Task { await loadRepoFiles(repo) }
                        }
                    }
                )) { repo in
                    HStack {
                        Text(repo.id)
                            .font(.system(size: 11.5))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        if let dl = repo.downloads {
                            Text(formatCompact(dl))
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .frame(width: 280)

                Divider().overlay(Color.white.opacity(0.08))

                if let repo = selectedRepo {
                    List(repoFiles) { file in
                        HStack {
                            VStack(alignment: .leading, spacing: 1) {
                                Text((file.path as NSString).lastPathComponent)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Text(file.formattedSize)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button("Get") {
                                let url = "https://huggingface.co/\(repo.id)/resolve/main/\(file.path)"
                                let name = (file.path as NSString).lastPathComponent
                                downloader.download(url: url, filename: name, to: client.modelsDirectory) {
                                    client.discoverModels()
                                }
                            }
                            .disabled(downloader.isDownloading)
                            .controlSize(.small)
                        }
                    }
                } else {
                    Text("Select a repository to view GGUF files")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
    }

    private var directURLView: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Paste a direct URL to a GGUF file.")
                .font(.system(size: 12.5))
                .foregroundStyle(.secondary)
            TextField("https://huggingface.co/.../model.gguf", text: $directURL)
                .textFieldStyle(.roundedBorder)
            HStack {
                Text("Saves to: \(client.modelsDirectory.path)")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Button("Download") {
                    let trimmed = directURL.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard let url = URL(string: trimmed) else { return }
                    let name = url.lastPathComponent.isEmpty ? "model.gguf" : url.lastPathComponent
                    downloader.download(url: trimmed, filename: name, to: client.modelsDirectory) {
                        client.discoverModels()
                    }
                }
                .disabled(downloader.isDownloading || directURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .buttonStyle(.borderedProminent)
            }
            Spacer()
        }
        .padding(18)
    }

    private var downloadFooter: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let name = downloader.activeFilename {
                HStack {
                    Text("Downloading \(name)")
                        .font(.system(size: 11.5, weight: .medium))
                        .lineLimit(1)
                    Spacer()
                    let got = ByteCountFormatter.string(fromByteCount: downloader.bytesReceived, countStyle: .file)
                    let tot = downloader.totalBytes > 0 ? ByteCountFormatter.string(fromByteCount: downloader.totalBytes, countStyle: .file) : "…"
                    Text(String(format: "%@ / %@ · %.1f MB/s", got, tot, downloader.speedMBps))
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Button("Cancel") { downloader.cancel() }
                        .controlSize(.mini)
                }
                ProgressView(value: downloader.totalBytes > 0 ? downloader.progress : 0.0)
                    .controlSize(.small)
            }
            if let err = downloader.errorMessage {
                Text("Download failed: \(err)")
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
    }

    private func tagPill(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 10, design: .monospaced))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 4))
    }

    private func runHFSearch() async {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty,
              let encoded = q.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://huggingface.co/api/models?search=\(encoded)&filter=gguf&sort=downloads&direction=-1&limit=15") else {
            return
        }
        isSearching = true
        searchError = nil
        defer { isSearching = false }
        do {
            let (data, _) = try await URLSession.shared.data(from: url)
            searchResults = try JSONDecoder().decode([HFRepo].self, from: data)
            selectedRepo = searchResults.first
            if let first = selectedRepo {
                await loadRepoFiles(first)
            }
        } catch {
            searchError = error.localizedDescription
        }
    }

    private func loadRepoFiles(_ repo: HFRepo) async {
        guard let url = URL(string: "https://huggingface.co/api/models/\(repo.id)/tree/main") else { return }
        do {
            let (data, _) = try await URLSession.shared.data(from: url)
            let entries = try JSONDecoder().decode([HFFileEntry].self, from: data)
            repoFiles = entries.filter { $0.path.lowercased().hasSuffix(".gguf") }
        } catch {
            repoFiles = []
        }
    }

    private func formatCompact(_ n: Int) -> String {
        if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1_000_000) }
        if n >= 1_000 { return String(format: "%.1fK", Double(n) / 1_000) }
        return "\(n)"
    }
}
