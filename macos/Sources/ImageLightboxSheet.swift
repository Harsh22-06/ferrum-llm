import AppKit
import SwiftUI

struct ImagePreviewItem: Identifiable, Equatable {
    let id: UUID
    let imageData: Data
    let filename: String
    let width: Int
    let height: Int
    let byteCount: Int?
    let modeBadge: String

    init(
        id: UUID = UUID(),
        imageData: Data,
        filename: String,
        width: Int,
        height: Int,
        byteCount: Int? = nil,
        modeBadge: String
    ) {
        self.id = id
        self.imageData = imageData
        self.filename = filename
        self.width = width
        self.height = height
        self.byteCount = byteCount
        self.modeBadge = modeBadge
    }

    init(attached: AttachedImage, isNativeVision: Bool) {
        self.id = attached.id
        self.imageData = attached.encodedData
        self.filename = attached.filename
        self.width = attached.width
        self.height = attached.height
        self.byteCount = attached.byteCount
        self.modeBadge = isNativeVision ? "Vision" : "OCR"
    }

    static func fromStoredData(_ data: Data, index: Int, modeBadge: String) -> ImagePreviewItem {
        var width = 0
        var height = 0
        if let nsImg = NSImage(data: data),
           let cg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) {
            width = cg.width
            height = cg.height
        }
        return ImagePreviewItem(
            imageData: data,
            filename: "Image \(index + 1)",
            width: width,
            height: height,
            byteCount: data.count,
            modeBadge: modeBadge
        )
    }

    var formattedSize: String? {
        guard let byteCount, byteCount > 0 else { return nil }
        return ByteCountFormatter.string(fromByteCount: Int64(byteCount), countStyle: .file)
    }

    static func == (lhs: ImagePreviewItem, rhs: ImagePreviewItem) -> Bool {
        lhs.id == rhs.id &&
            lhs.filename == rhs.filename &&
            lhs.width == rhs.width &&
            lhs.height == rhs.height &&
            lhs.modeBadge == rhs.modeBadge &&
            lhs.imageData.count == rhs.imageData.count
    }
}

struct ImageLightboxSheet: View {
    let item: ImagePreviewItem
    @Environment(\.dismiss) private var dismiss

    private var isNativeVision: Bool {
        item.modeBadge == "Vision"
    }

    private var badgeColor: Color {
        isNativeVision
            ? Color(red: 0.28, green: 0.85, blue: 0.62)
            : Color(red: 0.96, green: 0.65, blue: 0.14)
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                HStack(spacing: 6) {
                    Image(systemName: isNativeVision ? "eye" : "doc.text.viewfinder")
                        .font(.system(size: 10, weight: .semibold))
                    Text(item.modeBadge)
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                }
                .foregroundStyle(badgeColor)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(badgeColor.opacity(0.16), in: Capsule())

                Text(item.filename)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(.white.opacity(0.92))
                    .lineLimit(1)
                    .truncationMode(.middle)

                if item.width > 0 && item.height > 0 {
                    Text("\(item.width)×\(item.height)")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                if let sizeLabel = item.formattedSize {
                    Text("· \(sizeLabel)")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                Spacer()

                Button("Done") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                    .controlSize(.small)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)

            Divider().overlay(Color.white.opacity(0.08))

            ZStack {
                Color(red: 0.03, green: 0.035, blue: 0.048)

                if let nsImg = NSImage(data: item.imageData) {
                    Image(nsImage: nsImg)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(Color.white.opacity(0.08), lineWidth: 1)
                        )
                        .padding(18)
                } else {
                    Text("Unable to preview image")
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 520, idealWidth: 720, minHeight: 420, idealHeight: 560)
        .background(Color(red: 0.055, green: 0.062, blue: 0.082))
        .preferredColorScheme(.dark)
    }
}
