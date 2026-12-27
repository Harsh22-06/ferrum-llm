import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (() -> Void)?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        if let iconURL = Bundle.main.url(forResource: "FerrumIcon", withExtension: "icns"),
           let iconImage = NSImage(contentsOf: iconURL) {
            NSApp.applicationIconImage = iconImage
        }
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        onTerminate?()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct FerrumApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var client = EngineClient()
    @StateObject private var downloader = ModelDownloader()
    @State private var showAnalytics = true
    @State private var showSettings = false
    @State private var showModelHub = false
    @State private var draftText = ""
    @State private var attachments: [AttachedFile] = []
    @State private var attachedImages: [AttachedImage] = []
    @State private var focusComposerTrigger = 0

    var body: some Scene {
        WindowGroup {
            HStack(spacing: 0) {
                NavigationSplitView {
                    SidebarView(client: client, onOpenHub: { showModelHub = true })
                        .navigationSplitViewColumnWidth(min: 200, ideal: 224, max: 280)
                } detail: {
                    ChatView(
                        client: client,
                        draftText: $draftText,
                        attachments: $attachments,
                        attachedImages: $attachedImages,
                        focusComposerTrigger: focusComposerTrigger
                    )
                }

                if showAnalytics {
                    AnalyticsSidebar(
                        client: client,
                        currentDraftPrompt: draftText,
                        onClose: {
                            withAnimation(.easeInOut(duration: 0.18)) {
                                showAnalytics = false
                            }
                        }
                    )
                    .transition(.move(edge: .trailing))
                }
            }
            .frame(minWidth: 880, minHeight: 560)
            .preferredColorScheme(.dark)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    HStack(spacing: 9) {
                        if case .starting = client.status {
                            ProgressView()
                                .controlSize(.mini)
                                .scaleEffect(0.8)
                                .frame(width: 11, height: 11)
                        } else {
                            Circle()
                                .fill(statusDotColor)
                                .frame(width: 7, height: 7)
                        }
                        Text(client.selectedModel?.shortName ?? "Ferrum")
                            .font(.system(size: 12.5, weight: .medium))
                            .lineLimit(1)
                        if case .starting = client.status {
                            Text("loading…")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(Color(red: 0.96, green: 0.65, blue: 0.14))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Color(red: 0.96, green: 0.65, blue: 0.14).opacity(0.14), in: Capsule())
                        } else if let arch = client.health?.arch {
                            Text(arch)
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Color.white.opacity(0.07), in: Capsule())
                        }
                        if client.health?.visionEnabled == true {
                            HStack(spacing: 4) {
                                Image(systemName: "eye")
                                    .font(.system(size: 9.5, weight: .semibold))
                                Text("vision")
                                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                            }
                            .foregroundStyle(Color(red: 0.28, green: 0.85, blue: 0.62))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color(red: 0.16, green: 0.78, blue: 0.56).opacity(0.14), in: Capsule())
                        }
                        if let ratio = contextUsageRatio, ratio >= 0.85 {
                            let isCritical = ratio >= 0.95
                            let tint = isCritical
                                ? Color(red: 0.96, green: 0.36, blue: 0.36)
                                : Color(red: 0.96, green: 0.65, blue: 0.14)
                            Button(action: {
                                Task { await client.resetContext() }
                            }) {
                                HStack(spacing: 4) {
                                    Image(systemName: "exclamationmark.triangle.fill")
                                        .font(.system(size: 8.5))
                                    Text("\(Int((min(1.0, ratio) * 100).rounded()))% ctx")
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .monospacedDigit()
                                }
                                .foregroundStyle(tint)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(tint.opacity(0.15), in: Capsule())
                            }
                            .buttonStyle(.plain)
                            .help("Context nearly full — click to reset KV cache (⌘K)")
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 4)
                }

                ToolbarItemGroup(placement: .primaryAction) {
                    Button(action: {
                        Task { await client.resetContext() }
                    }) {
                        Image(systemName: "arrow.counterclockwise")
                    }
                    .help("Reset KV cache (⌘K)")
                    .keyboardShortcut("k", modifiers: .command)

                    Button(action: { showSettings.toggle() }) {
                        Image(systemName: "slider.horizontal.3")
                    }
                    .help("Settings")
                    .popover(isPresented: $showSettings, arrowEdge: .bottom) {
                        SettingsPopover(client: client)
                    }

                    Button(action: {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            showAnalytics.toggle()
                        }
                    }) {
                        Image(systemName: "sidebar.right")
                    }
                    .help("Toggle Analytics (⌘⌥I)")
                    .keyboardShortcut("i", modifiers: [.command, .option])
                }
            }
            .sheet(isPresented: $showModelHub) {
                ModelHubSheet(client: client, downloader: downloader)
            }
            .onAppear {
                let engineRef = client
                appDelegate.onTerminate = { [weak engineRef] in
                    Task { @MainActor in
                        engineRef?.shutdown()
                    }
                }
            }
        }
        .windowStyle(.titleBar)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Chat") {
                    client.newConversation()
                    focusComposerTrigger += 1
                }
                .keyboardShortcut("n", modifiers: [.command, .shift])

                Button("Focus Composer") {
                    focusComposerTrigger += 1
                }
                .keyboardShortcut("l", modifiers: .command)

                Button("Stop Generation") {
                    client.cancelGeneration()
                }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!client.isGenerating)

                Divider()

                Button("Download Models…") {
                    showModelHub = true
                }
                .keyboardShortcut("d", modifiers: .command)

                Button("Export Chat as Markdown…") {
                    ConversationStore.exportMarkdown(client.activeConversation)
                }
                .keyboardShortcut("e", modifiers: .command)
            }
        }
    }

    private var contextUsageRatio: Double? {
        guard let h = client.health, h.maxCtx > 0 else { return nil }
        return Double(h.kvUsed) / Double(h.maxCtx)
    }

    private var statusDotColor: Color {
        switch client.status {
        case .ready: return Color(red: 0.16, green: 0.78, blue: 0.56)
        case .starting: return Color(red: 0.96, green: 0.65, blue: 0.14)
        case .failed: return .red
        case .idle: return .gray
        }
    }
}
