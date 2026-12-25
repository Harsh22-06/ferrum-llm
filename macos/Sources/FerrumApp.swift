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
                        attachments: $attachments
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
                        Circle()
                            .fill(statusDotColor)
                            .frame(width: 7, height: 7)
                        Text(client.selectedModel?.shortName ?? "Ferrum")
                            .font(.system(size: 12.5, weight: .medium))
                            .lineLimit(1)
                        if let arch = client.health?.arch {
                            Text(arch)
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Color.white.opacity(0.07), in: Capsule())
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
                }
                .keyboardShortcut("n", modifiers: .command)

                Button("Download Models…") {
                    showModelHub = true
                }
                .keyboardShortcut("d", modifiers: .command)

                Divider()

                Button("Export Chat as Markdown…") {
                    ConversationStore.exportMarkdown(client.activeConversation)
                }
                .keyboardShortcut("e", modifiers: .command)
            }
        }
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
