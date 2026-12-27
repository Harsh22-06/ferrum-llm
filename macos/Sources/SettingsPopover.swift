import SwiftUI

struct SettingsPopover: View {
    @ObservedObject var client: EngineClient

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Mode")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                Picker("Mode", selection: $client.settings.mode) {
                    Text("Speculative").tag("spec")
                    Text("Vanilla").tag("vanilla")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            Toggle("Highlight SAM drafts", isOn: $client.settings.highlightDrafts)
                .font(.system(size: 12))

            if client.health?.arch == "qwen3" {
                Toggle("Qwen3 thinking mode", isOn: $client.settings.enableThinking)
                    .font(.system(size: 12))
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Backend")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                Picker("Backend", selection: Binding(
                    get: { client.settings.device },
                    set: { newVal in
                        if newVal != client.settings.device {
                            client.settings.device = newVal
                            client.restartCurrentModel()
                        }
                    }
                )) {
                    Text("Auto").tag("auto")
                    Text("Metal").tag("metal")
                    Text("CPU").tag("cpu")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            HStack {
                Text("Context")
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                Spacer()
                Picker("Context", selection: Binding(
                    get: { client.settings.contextLength },
                    set: { newVal in
                        if newVal != client.settings.contextLength {
                            client.settings.contextLength = newVal
                            client.restartCurrentModel()
                        }
                    }
                )) {
                    Text("2048").tag(2048)
                    Text("4096").tag(4096)
                    Text("8192").tag(8192)
                    Text("16384").tag(16384)
                }
                .labelsHidden()
                .frame(width: 96)
            }

            Divider()

            sliderRow(
                title: "Temperature",
                valueText: String(format: "%.2f", client.settings.temperature),
                value: $client.settings.temperature,
                range: 0...1.5,
                step: 0.05
            )

            sliderRow(
                title: "Max Tokens",
                valueText: "\(client.settings.maxTokens)",
                value: Binding(
                    get: { Double(client.settings.maxTokens) },
                    set: { client.settings.maxTokens = Int($0) }
                ),
                range: 64...2048,
                step: 64
            )

            sliderRow(
                title: "Draft Cap",
                valueText: "\(client.settings.maxDraftLen)",
                value: Binding(
                    get: { Double(client.settings.maxDraftLen) },
                    set: { client.settings.maxDraftLen = Int($0) }
                ),
                range: 1...16,
                step: 1
            )

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("System Prompt")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Reset") {
                        client.resetDefaultSystemPrompt()
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                }

                HStack(spacing: 5) {
                    ForEach(SystemPromptPreset.presets) { preset in
                        Button(preset.label) {
                            if preset.id == "default" {
                                client.resetDefaultSystemPrompt()
                            } else {
                                client.settings.systemPrompt = preset.prompt
                                client.settings.systemPromptCustomized = true
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }

                TextEditor(text: Binding(
                    get: { client.settings.systemPrompt },
                    set: {
                        client.settings.systemPrompt = $0
                        client.settings.systemPromptCustomized = true
                    }
                ))
                .font(.system(size: 11.5))
                .frame(height: 60)
                .padding(4)
                .background(Color.black.opacity(0.25), in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.white.opacity(0.1), lineWidth: 1))
            }
        }
        .padding(14)
        .frame(width: 280)
    }

    private func sliderRow(
        title: String,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double
    ) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(title)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(valueText)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.primary)
            }
            Slider(value: value, in: range, step: step)
                .controlSize(.small)
        }
    }
}
