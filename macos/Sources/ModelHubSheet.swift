import Darwin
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
    let isProjector: Bool

    init(
        title: String,
        arch: String,
        quant: String,
        sizeLabel: String,
        filename: String,
        url: String,
        isProjector: Bool = false
    ) {
        self.title = title
        self.arch = arch
        self.quant = quant
        self.sizeLabel = sizeLabel
        self.filename = filename
        self.url = url
        self.isProjector = isProjector
    }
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
        title: "Gemma-3-4B Vision Projector (mmproj)",
        arch: "gemma3",
        quant: "F16",
        sizeLabel: "811 MB",
        filename: "gemma-3-4b-it-mmproj-f16.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/mmproj-F16.gguf",
        isProjector: true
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

private final class DownloadRunner: NSObject, URLSessionDataDelegate, URLSessionDownloadDelegate {
    private enum Mode {
        case probing
        case parallelRange
        case singleStream
    }

    private struct ChunkState {
        let start: Int64
        let end: Int64
        var offset: Int64
    }

    private static let numConnections = 6
    private static let minParallelBytes: Int64 = 8 * 1024 * 1024

    private let sourceURL: URL
    private let finalURL: URL
    private let partURL: URL
    private let onProgress: (Int64, Int64, Double) -> Void
    private let onComplete: (String?) -> Void

    private let lock = NSLock()
    private let queue: OperationQueue
    private var session: URLSession!

    private var mode: Mode = .probing
    private var probeTaskID: Int = -1
    private var downloadTaskID: Int = -1
    private var chunks: [Int: ChunkState] = [:]
    private var expectedChunks: Int = 0
    private var completedChunks: Int = 0

    private var fd: Int32 = -1
    private var totalBytes: Int64 = 0
    private var bytesWritten: Int64 = 0
    private var downloadMoved = false
    private var cancelled = false
    private var finished = false

    private var lastReportTime: TimeInterval = 0
    private var lastReportBytes: Int64 = 0
    private var smoothedMBps: Double = 0

    init(
        url: URL,
        finalURL: URL,
        partURL: URL,
        onProgress: @escaping (Int64, Int64, Double) -> Void,
        onComplete: @escaping (String?) -> Void
    ) {
        self.sourceURL = url
        self.finalURL = finalURL
        self.partURL = partURL
        self.onProgress = onProgress
        self.onComplete = onComplete

        let q = OperationQueue()
        q.name = "dev.ferrum.llm.downloader"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated
        self.queue = q

        super.init()

        let cfg = URLSessionConfiguration.ephemeral
        cfg.urlCache = nil
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.httpMaximumConnectionsPerHost = 8
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 6 * 3600
        cfg.waitsForConnectivity = true
        self.session = URLSession(configuration: cfg, delegate: self, delegateQueue: q)
    }

    func start() {
        var req = URLRequest(url: sourceURL)
        req.httpMethod = "GET"
        req.setValue("bytes=0-0", forHTTPHeaderField: "Range")
        req.cachePolicy = .reloadIgnoringLocalCacheData
        let task = session.dataTask(with: req)
        lock.withLock {
            probeTaskID = task.taskIdentifier
        }
        task.resume()
    }

    func cancel() {
        let shouldFinish: Bool = lock.withLock {
            if cancelled || finished { return false }
            cancelled = true
            finished = true
            return true
        }
        guard shouldFinish else { return }
        session.invalidateAndCancel()
        queue.addOperation { [weak self] in
            guard let self else { return }
            self.cleanupFile(removePart: true)
            self.onComplete(nil)
        }
    }

    private func isStopped() -> Bool {
        lock.withLock { cancelled || finished }
    }

    private func cleanupFile(removePart: Bool) {
        if fd >= 0 {
            Darwin.close(fd)
            fd = -1
        }
        if removePart {
            try? FileManager.default.removeItem(at: partURL)
        }
    }

    private func fail(_ message: String) {
        let shouldNotify: Bool = lock.withLock {
            if finished { return false }
            finished = true
            return !cancelled
        }
        cleanupFile(removePart: true)
        session.invalidateAndCancel()
        if shouldNotify {
            onComplete(message)
        }
    }

    private func succeed() {
        let shouldNotify: Bool = lock.withLock {
            if finished || cancelled { return false }
            finished = true
            return true
        }
        session.finishTasksAndInvalidate()
        if shouldNotify {
            onComplete(nil)
        }
    }

    private func reportProgress(bytes: Int64, total: Int64, force: Bool = false) {
        let now = ProcessInfo.processInfo.systemUptime
        if lastReportTime == 0 {
            lastReportTime = now
            lastReportBytes = bytes
            return
        }
        let dt = now - lastReportTime
        if !force && dt < 0.2 { return }
        let deltaBytes = max(0, bytes - lastReportBytes)
        let instantMBps = dt > 0 ? (Double(deltaBytes) / 1_048_576.0) / dt : 0
        if smoothedMBps == 0 {
            smoothedMBps = instantMBps
        } else {
            smoothedMBps = 0.35 * instantMBps + 0.65 * smoothedMBps
        }
        lastReportTime = now
        lastReportBytes = bytes
        onProgress(bytes, total, smoothedMBps)
    }

    private static func parseContentRangeTotal(_ header: String?) -> Int64? {
        guard let header, let slash = header.lastIndex(of: "/") else { return nil }
        let totalStr = header[header.index(after: slash)...].trimmingCharacters(in: .whitespaces)
        guard totalStr != "*", let value = Int64(totalStr), value > 0 else { return nil }
        return value
    }

    private func startParallelRange(resolvedURL: URL, total: Int64) {
        let opened = Darwin.open(partURL.path, O_CREAT | O_TRUNC | O_RDWR, 0o644)
        guard opened >= 0 else {
            fail("Cannot create temp file: \(String(cString: strerror(errno)))")
            return
        }
        fd = opened
        if ftruncate(fd, off_t(total)) != 0 {
            fail("Cannot pre-allocate file: \(String(cString: strerror(errno)))")
            return
        }

        mode = .parallelRange
        totalBytes = total
        bytesWritten = 0
        completedChunks = 0
        chunks.removeAll()
        lastReportTime = ProcessInfo.processInfo.systemUptime
        lastReportBytes = 0
        smoothedMBps = 0
        onProgress(0, total, 0)

        let n = Self.numConnections
        let chunkSize = total / Int64(n)
        var tasks: [URLSessionDataTask] = []
        tasks.reserveCapacity(n)

        for i in 0..<n {
            let start = Int64(i) * chunkSize
            let end = (i == n - 1) ? (total - 1) : (start + chunkSize - 1)
            var req = URLRequest(url: resolvedURL)
            req.httpMethod = "GET"
            req.setValue("bytes=\(start)-\(end)", forHTTPHeaderField: "Range")
            req.cachePolicy = .reloadIgnoringLocalCacheData
            let task = session.dataTask(with: req)
            chunks[task.taskIdentifier] = ChunkState(start: start, end: end, offset: start)
            tasks.append(task)
        }
        expectedChunks = tasks.count
        for task in tasks {
            task.resume()
        }
    }

    private func startSingleStream(resolvedURL: URL, expectedTotal: Int64) {
        mode = .singleStream
        totalBytes = expectedTotal
        bytesWritten = 0
        downloadMoved = false
        lastReportTime = ProcessInfo.processInfo.systemUptime
        lastReportBytes = 0
        smoothedMBps = 0
        onProgress(0, expectedTotal, 0)

        var req = URLRequest(url: resolvedURL)
        req.httpMethod = "GET"
        req.cachePolicy = .reloadIgnoringLocalCacheData
        let task = session.downloadTask(with: req)
        downloadTaskID = task.taskIdentifier
        task.resume()
    }

    private func pwriteAll(data: Data, offset: Int64) -> Bool {
        guard fd >= 0 else { return false }
        return data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return true }
            var remaining = raw.count
            var cursor = 0
            while remaining > 0 {
                let written = Darwin.pwrite(fd, base.advanced(by: cursor), remaining, off_t(offset + Int64(cursor)))
                if written < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if written == 0 {
                    return false
                }
                remaining -= written
                cursor += written
            }
            return true
        }
    }

    // MARK: - URLSessionDataDelegate

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        if isStopped() {
            completionHandler(.cancel)
            return
        }

        let isProbe = lock.withLock { dataTask.taskIdentifier == probeTaskID }
        guard let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            fail("Invalid server response.")
            return
        }

        if isProbe {
            let resolvedURL = http.url ?? sourceURL
            guard (200..<300).contains(http.statusCode) else {
                completionHandler(.cancel)
                fail("HTTP \(http.statusCode)")
                return
            }

            let contentRange = http.value(forHTTPHeaderField: "Content-Range")
            if http.statusCode == 206,
               let total = Self.parseContentRangeTotal(contentRange),
               total >= Self.minParallelBytes {
                completionHandler(.cancel)
                startParallelRange(resolvedURL: resolvedURL, total: total)
            } else {
                let expected = http.expectedContentLength > 0 ? http.expectedContentLength : 0
                completionHandler(.cancel)
                startSingleStream(resolvedURL: resolvedURL, expectedTotal: expected)
            }
            return
        }

        guard mode == .parallelRange else {
            completionHandler(.cancel)
            return
        }

        guard http.statusCode == 206 else {
            completionHandler(.cancel)
            fail("Server rejected range request (HTTP \(http.statusCode)).")
            return
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        if isStopped() || mode != .parallelRange { return }
        guard var chunk = chunks[dataTask.taskIdentifier] else { return }

        let count = Int64(data.count)
        guard chunk.offset + count <= chunk.end + 1 else {
            fail("Server returned more bytes than requested for range \(chunk.start)-\(chunk.end).")
            return
        }

        guard pwriteAll(data: data, offset: chunk.offset) else {
            fail("Disk write failed: \(String(cString: strerror(errno)))")
            return
        }

        chunk.offset += count
        chunks[dataTask.taskIdentifier] = chunk
        bytesWritten += count
        reportProgress(bytes: bytesWritten, total: totalBytes)
    }

    // MARK: - URLSessionDownloadDelegate

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        if isStopped() || mode != .singleStream { return }
        let expected = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : totalBytes
        if expected > 0 { totalBytes = expected }
        self.bytesWritten = totalBytesWritten
        reportProgress(bytes: totalBytesWritten, total: totalBytes)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        if isStopped() || mode != .singleStream { return }
        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            fail("HTTP \(http.statusCode)")
            return
        }
        do {
            if FileManager.default.fileExists(atPath: finalURL.path) {
                try FileManager.default.removeItem(at: finalURL)
            }
            try FileManager.default.moveItem(at: location, to: finalURL)
            downloadMoved = true
        } catch {
            fail("Failed to save file: \(error.localizedDescription)")
        }
    }

    // MARK: - URLSessionTaskDelegate

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if isStopped() { return }

        let isProbe = lock.withLock { task.taskIdentifier == probeTaskID }
        if isProbe {
            if mode == .probing, let error {
                let nsErr = error as NSError
                if !(nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled) {
                    fail(error.localizedDescription)
                }
            }
            return
        }

        if mode == .singleStream {
            if let error {
                fail(error.localizedDescription)
                return
            }
            if downloadMoved {
                reportProgress(bytes: bytesWritten, total: max(totalBytes, bytesWritten), force: true)
                succeed()
            } else {
                fail("Download ended without saving file.")
            }
            return
        }

        guard mode == .parallelRange else { return }
        if let error {
            fail(error.localizedDescription)
            return
        }
        guard let chunk = chunks.removeValue(forKey: task.taskIdentifier) else { return }
        guard chunk.offset == chunk.end + 1 else {
            fail("Incomplete chunk \(chunk.start)-\(chunk.end) (received \(chunk.offset - chunk.start) bytes).")
            return
        }

        completedChunks += 1
        if completedChunks == expectedChunks {
            cleanupFile(removePart: false)
            do {
                if FileManager.default.fileExists(atPath: finalURL.path) {
                    try FileManager.default.removeItem(at: finalURL)
                }
                try FileManager.default.moveItem(at: partURL, to: finalURL)
                reportProgress(bytes: bytesWritten, total: totalBytes, force: true)
                succeed()
            } catch {
                fail("Failed to finalize file: \(error.localizedDescription)")
            }
        }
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

    private var runner: DownloadRunner?
    private var activeToken: UUID?

    var isDownloading: Bool { activeFilename != nil }

    func download(url urlString: String, filename: String, to modelsDir: URL, onComplete: @escaping () -> Void) {
        guard let url = URL(string: urlString), !isDownloading else { return }
        try? FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)

        let cleanName = filename.lowercased().hasSuffix(".gguf") ? filename : "\(filename).gguf"
        let finalURL = modelsDir.appendingPathComponent(cleanName)
        let partURL = modelsDir.appendingPathComponent("\(cleanName).part")

        let token = UUID()
        activeToken = token
        activeFilename = cleanName
        progress = 0
        bytesReceived = 0
        totalBytes = 0
        speedMBps = 0
        errorMessage = nil

        let newRunner = DownloadRunner(
            url: url,
            finalURL: finalURL,
            partURL: partURL,
            onProgress: { [weak self] received, total, mbps in
                Task { @MainActor [weak self] in
                    guard let self, self.activeToken == token else { return }
                    self.bytesReceived = received
                    self.totalBytes = total
                    if total > 0 {
                        self.progress = min(1.0, Double(received) / Double(total))
                    }
                    self.speedMBps = mbps
                }
            },
            onComplete: { [weak self] errorMsg in
                Task { @MainActor [weak self] in
                    guard let self, self.activeToken == token else { return }
                    self.runner = nil
                    self.activeToken = nil
                    self.errorMessage = errorMsg
                    self.resetState()
                    if errorMsg == nil {
                        onComplete()
                    }
                }
            }
        )
        runner = newRunner
        newRunner.start()
    }

    func cancel() {
        let active = runner
        runner = nil
        activeToken = nil
        active?.cancel()
        errorMessage = nil
        resetState()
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
                    let projectorURL = client.modelsDirectory.appendingPathComponent(item.filename)
                    let projectorExists = item.isProjector && FileManager.default.fileExists(atPath: projectorURL.path)
                    let existing = item.isProjector
                        ? nil
                        : client.models.first { $0.name.lowercased() == item.filename.lowercased() }
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(item.title)
                                    .font(.system(size: 13, weight: .medium))
                                if item.isProjector || item.filename.lowercased().contains("gemma-3-4b") {
                                    Image(systemName: "eye")
                                        .font(.system(size: 10, weight: .semibold))
                                        .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                                        .help("Vision capable")
                                }
                                if item.arch == "qwen3" {
                                    Image(systemName: "brain")
                                        .font(.system(size: 9.5, weight: .medium))
                                        .foregroundStyle(Color(red: 0.68, green: 0.62, blue: 0.98))
                                        .help("Reasoning / thinking mode")
                                }
                                if item.filename.lowercased().contains("coder") {
                                    Image(systemName: "chevron.left.forwardslash.chevron.right")
                                        .font(.system(size: 9.5, weight: .semibold))
                                        .foregroundStyle(Color(red: 0.38, green: 0.78, blue: 0.98))
                                        .help("Code-specialized")
                                }
                            }
                            HStack(spacing: 6) {
                                tagPill(item.arch)
                                tagPill(item.quant)
                                if item.isProjector {
                                    tagPill("vision")
                                }
                                Text(item.sizeLabel)
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        if projectorExists {
                            Text("Vision Ready")
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.14), in: Capsule())
                        } else if let existing {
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
                                    if item.isProjector,
                                       client.selectedModel?.name.lowercased().contains("gemma-3-4b") == true {
                                        client.restartCurrentModel()
                                    }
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
