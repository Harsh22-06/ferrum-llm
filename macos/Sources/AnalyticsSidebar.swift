import AppKit
import SwiftUI

struct AnalyticsSidebar: View {
    @ObservedObject var client: EngineClient
    let currentDraftPrompt: String
    let onClose: () -> Void
    @State private var copiedAPI = false

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Analytics")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.88))
                Spacer()
                Button(action: onClose) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 20, height: 20)
                }
                .buttonStyle(.plain)
                .help("Hide Analytics")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)

            Divider().overlay(Color.white.opacity(0.07))

            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    metricsSection
                    sparklineSection
                    benchmarkSection
                    runtimeSection
                }
                .padding(14)
            }
        }
        .frame(width: 276)
        .background(Color(red: 0.06, green: 0.068, blue: 0.088))
        .overlay(alignment: .leading) {
            Rectangle()
                .fill(Color.white.opacity(0.08))
                .frame(width: 1)
        }
    }

    private var metricsSection: some View {
        let t = client.lastTelemetry
        return VStack(alignment: .leading, spacing: 8) {
            sectionLabel("THROUGHPUT")
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                MetricTile(
                    label: "Decode",
                    value: t.map { String(format: "%.1f", $0.decodeTokPerSec) } ?? "—",
                    unit: t == nil ? nil : "tok/s",
                    accent: Color(red: 0.96, green: 0.56, blue: 0.24)
                )
                MetricTile(
                    label: "Prefill",
                    value: t.map { String(format: "%.0f", $0.prefillTokPerSec) } ?? "—",
                    unit: t == nil ? nil : "tok/s",
                    accent: .white.opacity(0.92)
                )
            }

            sectionLabel("SPECULATION")
                .padding(.top, 4)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                MetricTile(
                    label: "Accept Rate",
                    value: t.map { String(format: "%.1f%%", $0.acceptanceRatePct) } ?? "—",
                    unit: nil,
                    accent: Color(red: 0.28, green: 0.85, blue: 0.62)
                )
                MetricTile(
                    label: "Tok / Step",
                    value: t.map { String(format: "%.2f", $0.meanTokensPerStep) } ?? "—",
                    unit: nil,
                    accent: Color(red: 0.30, green: 0.82, blue: 0.94)
                )
                MetricTile(
                    label: "Passes Saved",
                    value: t.map { "\($0.passesSaved)" } ?? "—",
                    unit: nil,
                    accent: .white.opacity(0.85)
                )
                MetricTile(
                    label: "Prefix Cache",
                    value: t.map { "\($0.prefixCacheHit)" } ?? "—",
                    unit: t == nil ? nil : "tok",
                    accent: .white.opacity(0.85)
                )
            }

            if let pct = t?.acceptanceRatePct {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.white.opacity(0.07))
                        Capsule()
                            .fill(Color(red: 0.20, green: 0.80, blue: 0.58))
                            .frame(width: geo.size.width * CGFloat(min(max(pct, 0), 100) / 100))
                    }
                }
                .frame(height: 3)
                .padding(.top, 2)
            }
        }
    }

    private var sparklineSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                sectionLabel("STEP CADENCE")
                Spacer()
                if !client.sparkHistory.isEmpty {
                    let avg = Double(client.sparkHistory.reduce(0, +)) / Double(client.sparkHistory.count)
                    Text(String(format: "avg %.2f", avg))
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }

            SparklineCanvas(values: client.sparkHistory)
                .frame(height: 64)
                .padding(8)
                .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
        }
    }

    private var benchmarkSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionLabel("BENCHMARK")

            Button(action: {
                Task { await client.runRace(prompt: currentDraftPrompt) }
            }) {
                HStack {
                    if client.isRacing {
                        ProgressView().controlSize(.mini)
                    } else {
                        Image(systemName: "bolt.horizontal")
                            .font(.system(size: 11))
                    }
                    Text(client.isRacing ? "Running…" : "Compare Vanilla vs. Spec")
                        .font(.system(size: 11.5, weight: .medium))
                    Spacer()
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(Color.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.white.opacity(0.09), lineWidth: 1))
            }
            .buttonStyle(.plain)
            .disabled(client.status != .ready || client.isGenerating || client.isRacing)

            if let race = client.raceResult {
                VStack(spacing: 6) {
                    raceRow("Vanilla", String(format: "%.1f tok/s", race.vanilla.decodeTokPerSec), .secondary)
                    raceRow("Spec (SAM)", String(format: "%.1f tok/s", race.spec.decodeTokPerSec), Color(red: 0.28, green: 0.85, blue: 0.62))
                    raceRow("Speedup", String(format: "%.2fx", race.speedup), Color(red: 0.30, green: 0.82, blue: 0.94))
                    raceRow("Parity", race.lossless ? "Lossless" : "Mismatch", race.lossless ? Color(red: 0.28, green: 0.85, blue: 0.62) : .red)
                }
                .padding(10)
                .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
            }
        }
    }

    private var runtimeSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionLabel("RUNTIME")

            if let h = client.health {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(h.isMetal ? Color(red: 0.20, green: 0.80, blue: 0.58) : Color.orange)
                            .frame(width: 6, height: 6)
                        Text(h.device)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.85))
                            .lineLimit(1)
                    }

                    let ctxRatio = Double(h.kvUsed) / Double(max(1, h.maxCtx))
                    let isCtxCritical = ctxRatio >= 0.95
                    let isCtxWarn = ctxRatio >= 0.85
                    let ctxTint: Color = isCtxCritical
                        ? Color(red: 0.96, green: 0.36, blue: 0.36)
                        : (isCtxWarn ? Color(red: 0.96, green: 0.65, blue: 0.14) : Color.white.opacity(0.55))

                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 5) {
                            Text("Context")
                                .font(.system(size: 10.5))
                                .foregroundStyle(isCtxWarn ? ctxTint : .secondary)
                            if isCtxWarn {
                                Button("Reset") {
                                    Task { await client.resetContext() }
                                }
                                .buttonStyle(.plain)
                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(ctxTint)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(ctxTint.opacity(0.16), in: Capsule())
                                .help("Reset KV cache (⌘K)")
                            }
                            Spacer()
                            Text("\(h.kvUsed) / \(h.maxCtx)")
                                .font(.system(size: 10.5, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(isCtxWarn ? ctxTint : .secondary)
                        }
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.white.opacity(0.08))
                                Capsule()
                                    .fill(ctxTint)
                                    .frame(width: geo.size.width * CGFloat(min(1.0, ctxRatio)))
                            }
                        }
                        .frame(height: 3)
                    }

                    HStack(spacing: 8) {
                        Text("\(h.nLayers)L")
                        Text("·")
                        Text("\(h.hiddenDim)d")
                        Text("·")
                        Text("\(h.samStates) SAM")
                    }
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(.secondary)

                    Divider().overlay(Color.white.opacity(0.06))

                    HStack(spacing: 6) {
                        Text(client.apiEndpointURL.replacingOccurrences(of: "http://", with: ""))
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Button(action: {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(client.apiEndpointURL, forType: .string)
                            copiedAPI = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { copiedAPI = false }
                        }) {
                            Image(systemName: copiedAPI ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 9.5))
                                .foregroundStyle(copiedAPI ? Color(red: 0.28, green: 0.85, blue: 0.62) : .secondary)
                        }
                        .buttonStyle(.plain)
                        .help("Copy OpenAI-compatible API endpoint")
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
            } else {
                Text("Not connected")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func sectionLabel(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 10, weight: .semibold))
            .tracking(0.8)
            .foregroundStyle(.secondary)
    }

    private func raceRow(_ label: String, _ value: String, _ color: Color) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(color)
        }
    }
}

private struct MetricTile: View {
    let label: String
    let value: String
    let unit: String?
    let accent: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value)
                    .font(.system(size: 15, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(accent)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
                if let unit {
                    Text(unit)
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
    }
}

private struct SparklineCanvas: View {
    let values: [Int]

    var body: some View {
        Canvas { ctx, size in
            let baselineY = size.height - 4
            var base = Path()
            base.move(to: CGPoint(x: 0, y: baselineY))
            base.addLine(to: CGPoint(x: size.width, y: baselineY))
            ctx.stroke(base, with: .color(.white.opacity(0.08)), lineWidth: 1)

            guard !values.isEmpty else { return }
            let maxVal = max(2.0, Double(values.max() ?? 2))
            let n = values.count
            let points: [CGPoint] = values.enumerated().map { idx, val in
                let x = n == 1 ? size.width * 0.5 : (Double(idx) / Double(n - 1)) * size.width
                let y = baselineY - (Double(val) / maxVal) * (baselineY - 4)
                return CGPoint(x: x, y: y)
            }

            if points.count >= 2 {
                var area = Path()
                area.move(to: CGPoint(x: points[0].x, y: baselineY))
                for p in points { area.addLine(to: p) }
                area.addLine(to: CGPoint(x: points.last!.x, y: baselineY))
                area.closeSubpath()
                ctx.fill(area, with: .color(Color(red: 0.20, green: 0.80, blue: 0.92).opacity(0.14)))

                var line = Path()
                line.move(to: points[0])
                for p in points.dropFirst() { line.addLine(to: p) }
                ctx.stroke(line, with: .color(Color(red: 0.30, green: 0.82, blue: 0.94)), lineWidth: 1.75)
            } else if let p = points.first {
                let dot = Path(ellipseIn: CGRect(x: p.x - 2.5, y: p.y - 2.5, width: 5, height: 5))
                ctx.fill(dot, with: .color(Color(red: 0.30, green: 0.82, blue: 0.94)))
            }
        }
    }
}
