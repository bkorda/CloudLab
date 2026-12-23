import Foundation

struct HealthResponse: Codable, Sendable {
    let status: String
    let modelVersion: String

    enum CodingKeys: String, CodingKey {
        case status
        case modelVersion = "model_version"
    }
}

struct ImageMeta: Codable, Sendable {
    let width: Int
    let height: Int
}

struct TimingsMs: Codable, Sendable {
    let decode: Int
    let inference: Int
    let total: Int
}

struct Detection: Codable, Sendable {
    let label: String
    let confidence: Double
    let bbox: [Int]
}

struct InferenceResponse: Codable, Sendable {
    let modelVersion: String
    let image: ImageMeta
    let timingsMs: TimingsMs
    let detections: [Detection]

    enum CodingKeys: String, CodingKey {
        case modelVersion = "model_version"
        case image
        case timingsMs = "timings_ms"
        case detections
    }
}

struct InferenceResult: Sendable {
    let response: InferenceResponse
    let clientRttMs: Double
    let payloadBytes: Int
}

enum ResizePreset: String, CaseIterable, Identifiable, Sendable {
    case px512 = "512"
    case px1024 = "1024"
    case original = "original"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .px512: return "512px"
        case .px1024: return "1024px"
        case .original: return "Original"
        }
    }

    var maxPixelSize: Int? {
        switch self {
        case .px512: return 512
        case .px1024: return 1024
        case .original: return nil
        }
    }
}

enum ImageOutputFormat: String, CaseIterable, Identifiable, Sendable {
    case jpeg = "jpeg"
    case png = "png"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .jpeg: return "JPEG"
        case .png: return "PNG"
        }
    }

    var contentType: String {
        switch self {
        case .jpeg: return "image/jpeg"
        case .png: return "image/png"
        }
    }

    var fileExtension: String {
        rawValue
    }
}

struct SourceImageInfo: Sendable {
    let width: Int
    let height: Int
    let byteCount: Int
    let formatName: String
    let exifOrientation: Int?
}
