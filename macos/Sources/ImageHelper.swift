import AppKit
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

struct AttachedImage: Identifiable, Equatable {
    let id = UUID()
    let filename: String
    let thumbnail: NSImage
    let thumbnailJPEG: Data
    let encodedData: Data
    let dataURI: String
    let width: Int
    let height: Int

    var byteCount: Int { encodedData.count }

    var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: Int64(byteCount), countStyle: .file)
    }

    static func == (lhs: AttachedImage, rhs: AttachedImage) -> Bool {
        lhs.id == rhs.id
    }
}

enum ImageHelper {
    static let supportedExtensions: Set<String> = [
        "png", "jpg", "jpeg", "webp", "heic", "heif", "tiff", "tif", "gif", "bmp",
    ]

    static func isImageURL(_ url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        if supportedExtensions.contains(ext) {
            return true
        }
        if let ut = UTType(filenameExtension: ext) {
            return ut.conforms(to: .image)
        }
        return false
    }

    static func load(from url: URL) -> AttachedImage? {
        guard let image = NSImage(contentsOf: url) else { return nil }
        return load(from: image, filename: url.lastPathComponent)
    }

    static func fromPasteboard(_ pasteboard: NSPasteboard = .general) -> AttachedImage? {
        if let fileURL = pasteboard.readObjects(forClasses: [NSURL.self], options: nil)?.first as? URL,
           isImageURL(fileURL),
           let loaded = load(from: fileURL) {
            return loaded
        }
        if let img = NSImage(pasteboard: pasteboard),
           let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil),
           cg.width > 0, cg.height > 0 {
            return load(from: img, filename: "pasted-image.png")
        }
        return nil
    }

    static func load(from image: NSImage, filename: String, maxDimension: CGFloat = 1280) -> AttachedImage? {
        guard let cgSource = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }
        let srcW = cgSource.width
        let srcH = cgSource.height
        guard srcW > 0, srcH > 0 else { return nil }

        let resized = resizeCGImage(cgSource, maxDimension: maxDimension) ?? cgSource
        let w = resized.width
        let h = resized.height

        let isSmallGraphic = max(w, h) <= 640
        let (encodedData, mime): (Data, String)
        if isSmallGraphic, let png = encodePNG(resized), png.count <= 2 * 1024 * 1024 {
            encodedData = png
            mime = "image/png"
        } else if let jpg = encodeJPEG(resized, quality: 0.88) {
            encodedData = jpg
            mime = "image/jpeg"
        } else if let png = encodePNG(resized) {
            encodedData = png
            mime = "image/png"
        } else {
            return nil
        }

        let thumbCG = resizeCGImage(resized, maxDimension: 180) ?? resized
        let thumbJPEG = encodeJPEG(thumbCG, quality: 0.82) ?? encodedData
        let thumbNS = NSImage(cgImage: thumbCG, size: NSSize(width: thumbCG.width, height: thumbCG.height))
        let dataURI = "data:\(mime);base64,\(encodedData.base64EncodedString())"

        return AttachedImage(
            filename: filename,
            thumbnail: thumbNS,
            thumbnailJPEG: thumbJPEG,
            encodedData: encodedData,
            dataURI: dataURI,
            width: w,
            height: h
        )
    }

    /// Run accurate on-device Apple Vision OCR (`VNRecognizeTextRequest`) on image bytes.
    static func recognizeText(in data: Data) async -> String {
        await Task.detached(priority: .userInitiated) {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = true

            let handler = VNImageRequestHandler(data: data, options: [:])
            do {
                try handler.perform([request])
            } catch {
                return ""
            }
            let observations = request.results ?? []
            let lines = observations.compactMap { $0.topCandidates(1).first?.string }
            return lines.joined(separator: "\n")
        }.value
    }

    private static func resizeCGImage(_ src: CGImage, maxDimension: CGFloat) -> CGImage? {
        let w = CGFloat(src.width)
        let h = CGFloat(src.height)
        let longest = max(w, h)
        let scale = longest > maxDimension ? (maxDimension / longest) : 1.0
        let targetW = max(1, Int((w * scale).rounded()))
        let targetH = max(1, Int((h * scale).rounded()))

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: targetW,
            height: targetH,
            bitsPerComponent: 8,
            bytesPerRow: targetW * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }
        ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: targetW, height: targetH))
        ctx.interpolationQuality = .high
        ctx.draw(src, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))
        return ctx.makeImage()
    }

    private static func encodeJPEG(_ cg: CGImage, quality: CGFloat) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
        CGImageDestinationAddImage(dest, cg, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }

    private static func encodePNG(_ cg: CGImage) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}
