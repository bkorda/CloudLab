import Foundation

enum InferenceAPIError: LocalizedError {
    case invalidBaseURL
    case badRequest(String)
    case payloadTooLarge(String)
    case rateLimited(String)
    case serviceUnavailable(String)
    case unexpectedStatus(Int, String)
    case invalidResponse
    case decodingFailed(String)
    case cancelled
    case networkError(String)

    var errorDescription: String? {
        switch self {
        case .invalidBaseURL:
            return "Invalid server URL. Use http:// or https://."
        case .badRequest(let detail):
            return "Bad Request (400): \(detail)"
        case .payloadTooLarge(let detail):
            return "Payload Too Large (413): \(detail)"
        case .rateLimited(let detail):
            return "Too Many Requests (429): \(detail)"
        case .serviceUnavailable(let detail):
            return "Service Unavailable (503): \(detail)"
        case .unexpectedStatus(let code, let detail):
            return "HTTP \(code): \(detail)"
        case .invalidResponse:
            return "Invalid server response."
        case .decodingFailed(let detail):
            return "Failed to parse JSON response: \(detail)"
        case .cancelled:
            return "Request cancelled."
        case .networkError(let detail):
            return "Network error: \(detail)"
        }
    }
}

private struct ErrorBody: Decodable {
    let detail: String?
}

final class InferenceAPIClient: Sendable {
    private let session: URLSession

    init(requestTimeout: TimeInterval = 60, resourceTimeout: TimeInterval = 90) {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = requestTimeout
        config.timeoutIntervalForResource = resourceTimeout
        config.waitsForConnectivity = false
        self.session = URLSession(configuration: config)
    }

    func checkHealth(baseURLString: String) async throws -> HealthResponse {
        let url = try makeEndpointURL(baseURLString: baseURLString, path: "/healthz")
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.timeoutInterval = 30

        do {
            try Task.checkCancellation()
            let (data, response) = try await session.data(for: request)
            try validateHTTPResponse(response, data: data)
            return try JSONDecoder().decode(HealthResponse.self, from: data)
        } catch let error as InferenceAPIError {
            throw error
        } catch is CancellationError {
            throw InferenceAPIError.cancelled
        } catch let urlError as URLError where urlError.code == .cancelled {
            throw InferenceAPIError.cancelled
        } catch let decodingError as DecodingError {
            throw InferenceAPIError.decodingFailed(decodingError.localizedDescription)
        } catch {
            throw InferenceAPIError.networkError(error.localizedDescription)
        }
    }

    func infer(baseURLString: String, image: PreparedImage) async throws -> InferenceResult {
        let url = try makeEndpointURL(baseURLString: baseURLString, path: "/v1/infer/sync")
        let boundary = "Boundary-\(UUID().uuidString)"
        let body = buildMultipartBody(
            boundary: boundary,
            fieldName: "file",
            filename: image.filename,
            contentType: image.contentType,
            fileData: image.data
        )

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.setValue("\(body.count)", forHTTPHeaderField: "Content-Length")
        request.httpBody = body

        let clock = ContinuousClock()
        let start = clock.now

        do {
            try Task.checkCancellation()
            let (data, response) = try await session.data(for: request)
            try Task.checkCancellation()
            try validateHTTPResponse(response, data: data)
            let decoded = try JSONDecoder().decode(InferenceResponse.self, from: data)
            let elapsed = start.duration(to: clock.now)
            let rttMs = Double(elapsed.components.seconds) * 1000.0
                + Double(elapsed.components.attoseconds) / 1e15
            return InferenceResult(
                response: decoded,
                clientRttMs: rttMs,
                payloadBytes: body.count
            )
        } catch let error as InferenceAPIError {
            throw error
        } catch is CancellationError {
            throw InferenceAPIError.cancelled
        } catch let urlError as URLError where urlError.code == .cancelled {
            throw InferenceAPIError.cancelled
        } catch let decodingError as DecodingError {
            throw InferenceAPIError.decodingFailed(decodingError.localizedDescription)
        } catch {
            throw InferenceAPIError.networkError(error.localizedDescription)
        }
    }

    private func makeEndpointURL(baseURLString: String, path: String) throws -> URL {
        let trimmed = baseURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              components.host != nil else {
            throw InferenceAPIError.invalidBaseURL
        }
        let normalizedBase = trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
        guard let url = URL(string: normalizedBase + path) else {
            throw InferenceAPIError.invalidBaseURL
        }
        return url
    }

    private func buildMultipartBody(
        boundary: String,
        fieldName: String,
        filename: String,
        contentType: String,
        fileData: Data
    ) -> Data {
        var data = Data()
        data.reserveCapacity(fileData.count + 256)

        func append(_ string: String) {
            if let bytes = string.data(using: .utf8) {
                data.append(bytes)
            }
        }

        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"\(fieldName)\"; filename=\"\(filename)\"\r\n")
        append("Content-Type: \(contentType)\r\n\r\n")
        data.append(fileData)
        append("\r\n--\(boundary)--\r\n")
        return data
    }

    private func validateHTTPResponse(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else {
            throw InferenceAPIError.invalidResponse
        }
        guard (200...299).contains(http.statusCode) else {
            let parsedDetail = (try? JSONDecoder().decode(ErrorBody.self, from: data))?.detail
            let fallback = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let detail = parsedDetail ?? (fallback?.isEmpty == false ? fallback! : "No details")

            switch http.statusCode {
            case 400: throw InferenceAPIError.badRequest(detail)
            case 413: throw InferenceAPIError.payloadTooLarge(detail)
            case 429: throw InferenceAPIError.rateLimited(detail)
            case 503: throw InferenceAPIError.serviceUnavailable(detail)
            default: throw InferenceAPIError.unexpectedStatus(http.statusCode, detail)
            }
        }
    }
}
