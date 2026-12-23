import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct PreparedImage: @unchecked Sendable {
    let cgImage: CGImage
    let data: Data
    let contentType: String
    let format: ImageOutputFormat
    let filename: String
    let width: Int
    let height: Int
    let source: SourceImageInfo
}

enum ImagePreparationError: LocalizedError {
    case invalidImageData
    case failedToNormalizeOrientation
    case failedToEncode(ImageOutputFormat)

    var errorDescription: String? {
        switch self {
        case .invalidImageData: "Could not decode the selected image."
        case .failedToNormalizeOrientation: "Could not normalize image orientation or resize image."
        case .failedToEncode(let format): "Could not encode image to \(format.label)."
        }
    }
}

enum ImagePreprocessor {
    /// Normalizes EXIF orientation, downscales to `preset.maxPixelSize` (without upscaling),
    /// and converts any supported input format into backend-compatible JPEG or PNG.
    static func prepare(
        rawData: Data,
        preset: ResizePreset,
        format: ImageOutputFormat = .jpeg,
        jpegQuality: Double = 0.82
    ) throws -> PreparedImage {
        let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let imageSource = CGImageSourceCreateWithData(rawData as CFData, sourceOptions as CFDictionary) else {
            throw ImagePreparationError.invalidImageData
        }

        let sourceInfo = try readSourceInfo(from: imageSource, byteCount: rawData.count)
        let originalMaxSide = max(sourceInfo.width, sourceInfo.height)
        let targetMaxSide = preset.maxPixelSize.map { min(originalMaxSide, $0) } ?? originalMaxSide
        let normalized = try normalizeAndResize(source: imageSource, maxPixelSize: targetMaxSide)
        let encoded = try encode(image: normalized, format: format, jpegQuality: jpegQuality)

        return PreparedImage(
            cgImage: normalized,
            data: encoded,
            contentType: format.contentType,
            format: format,
            filename: "photo_\(preset.rawValue).\(format.fileExtension)",
            width: normalized.width,
            height: normalized.height,
            source: sourceInfo
        )
    }

    private static func readSourceInfo(from source: CGImageSource, byteCount: Int) throws -> SourceImageInfo {
        guard let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = props[kCGImagePropertyPixelWidth] as? Int,
              let height = props[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0 else {
            throw ImagePreparationError.invalidImageData
        }

        let formatName = (CGImageSourceGetType(source) as String?)
            .flatMap(UTType.init)
            .flatMap { $0.preferredFilenameExtension?.uppercased() ?? $0.localizedDescription?.uppercased() }
            ?? "Image"

        return SourceImageInfo(width: width, height: height, byteCount: byteCount, formatName: formatName)
    }

    private static func normalizeAndResize(source: CGImageSource, maxPixelSize: Int) throws -> CGImage {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            throw ImagePreparationError.failedToNormalizeOrientation
        }
        return image
    }

    private static func encode(
        image: CGImage,
        format: ImageOutputFormat,
        jpegQuality: Double
    ) throws -> Data {
        let utType: UTType = (format == .jpeg) ? .jpeg : .png
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(output, utType.identifier as CFString, 1, nil) else {
            throw ImagePreparationError.failedToEncode(format)
        }
        let options: [CFString: Any] = (format == .jpeg)
            ? [kCGImageDestinationLossyCompressionQuality: jpegQuality]
            : [:]
        CGImageDestinationAddImage(destination, image, options as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw ImagePreparationError.failedToEncode(format)
        }
        return output as Data
    }
}
