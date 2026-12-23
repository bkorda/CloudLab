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
        case .invalidImageData:
            return "Could not decode the selected image."
        case .failedToNormalizeOrientation:
            return "Could not normalize image orientation or resize image."
        case .failedToEncode(let format):
            return "Could not encode image to \(format.label)."
        }
    }
}

enum ImagePreprocessor {
    /// Normalizes EXIF orientation, automatically downscales so max side <= preset.maxPixelSize
    /// (without upscaling), and converts any supported input format (e.g. HEIC/WebP/PNG/JPEG)
    /// into the requested backend-compatible output format (JPEG or PNG).
    static func prepare(
        rawData: Data,
        preset: ResizePreset,
        format: ImageOutputFormat = .jpeg,
        jpegQuality: Double = 0.82
    ) throws -> PreparedImage {
        let sourceOptions: [CFString: Any] = [
            kCGImageSourceShouldCache: false
        ]
        guard let imageSource = CGImageSourceCreateWithData(rawData as CFData, sourceOptions as CFDictionary) else {
            throw ImagePreparationError.invalidImageData
        }

        guard let props = CGImageSourceCopyPropertiesAtIndex(imageSource, 0, nil) as? [CFString: Any],
              let rawWidth = props[kCGImagePropertyPixelWidth] as? Int,
              let rawHeight = props[kCGImagePropertyPixelHeight] as? Int,
              rawWidth > 0, rawHeight > 0 else {
            throw ImagePreparationError.invalidImageData
        }

        let sourceTypeIdentifier = CGImageSourceGetType(imageSource) as String?
        let sourceFormatName = formatDisplayName(for: sourceTypeIdentifier)
        let exifOrientation = props[kCGImagePropertyOrientation] as? Int

        let sourceInfo = SourceImageInfo(
            width: rawWidth,
            height: rawHeight,
            byteCount: rawData.count,
            formatName: sourceFormatName,
            exifOrientation: exifOrientation
        )

        let originalMaxSide = max(rawWidth, rawHeight)
        let targetMaxSide: Int
        if let maxSide = preset.maxPixelSize {
            targetMaxSide = min(originalMaxSide, maxSide)
        } else {
            targetMaxSide = originalMaxSide
        }

        let thumbnailOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: targetMaxSide
        ]

        guard let normalized = CGImageSourceCreateThumbnailAtIndex(
            imageSource,
            0,
            thumbnailOptions as CFDictionary
        ) else {
            throw ImagePreparationError.failedToNormalizeOrientation
        }

        let targetUTType: UTType = (format == .jpeg) ? .jpeg : .png
        let outputData = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            outputData,
            targetUTType.identifier as CFString,
            1,
            nil
        ) else {
            throw ImagePreparationError.failedToEncode(format)
        }

        let encodeOptions: [CFString: Any]
        if format == .jpeg {
            encodeOptions = [kCGImageDestinationLossyCompressionQuality: jpegQuality]
        } else {
            encodeOptions = [:]
        }

        CGImageDestinationAddImage(destination, normalized, encodeOptions as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw ImagePreparationError.failedToEncode(format)
        }

        return PreparedImage(
            cgImage: normalized,
            data: outputData as Data,
            contentType: format.contentType,
            format: format,
            filename: "photo_\(preset.rawValue).\(format.fileExtension)",
            width: normalized.width,
            height: normalized.height,
            source: sourceInfo
        )
    }

    private static func formatDisplayName(for utiIdentifier: String?) -> String {
        guard let utiIdentifier, let utType = UTType(utiIdentifier) else {
            return "Image"
        }
        if let ext = utType.preferredFilenameExtension {
            return ext.uppercased()
        }
        return utType.localizedDescription?.uppercased() ?? "Image"
    }
}
