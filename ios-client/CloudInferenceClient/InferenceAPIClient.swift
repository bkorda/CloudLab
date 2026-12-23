import Foundation

enum InferenceAPIError: LocalizedError {
    case invalidBaseURL
    case httpStatus(Int, String)
    case invalidResponse
    case decodingFailed(String)
    case cancelled
    case networkError(String)

    var errorDescription: String? {
        switch self {
        case .invalidBaseURL: "Invalid server URL. Use http:// or https://."
        case .httpStatus(400, let detail): "Bad Request (400): \(detail)"
        case .httpStatus(413, let detail): "Payload Too Large (413): \(detail)"
        case .httpStatus(429, let detail): "Too Many Requests (429): \(detail)"
        case .httpStatus(503, let detail): "Service Unavailable (503): \(detail)"
        case .httpStatus(let code, let detail): "HTTP \(code): \(detail)"
        case .invalidResponse: "Invalid server response."
        case .decodingFailed(let detail): "Failed to parse JSON response: \(detail)"
        case .cancelled: "Request cancelled."
        case .networkError(let detail): "Network error: \(detail)"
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
        var request = URLRequest(url: try makeEndpointURL(baseURLString, path: "/healthz"))
        request.timeoutInterval = 30
        return try await send(request, as: HealthResponse.self)
    }

    func infer(baseURLString: String, image: PreparedImage) async throws -> InferenceResult {
        let boundary = "Boundary-\(UUID().uuidString)"
        let body = buildMultipartBody(boundary: boundary, image: image)

        var request = URLRequest(url: try makeEndpointURL(baseURLString, path: "/v1/infer/sync"))
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.setValue("\(body.count)", forHTTPHeaderField: "Content-Length")
        request.httpBody = body

        let clock = ContinuousClock()
        let start = clock.now
        let decoded = try await send(request, as: InferenceResponse.self)
        let elapsed = start.duration(to: clock.now)
        let rttMs = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1e15

        return InferenceResult(response: decoded, clientRttMs: rttMs, payloadBytes: body.count)
    }

    private func send<T: Decodable>(_ request: URLRequest, as type: T.Type) async throws -> T {
        do {
            try Task.checkCancellation()
            let (data, response) = try await session.data(for: request)
            try Task.checkCancellation()
            try validateHTTPResponse(response, data: data)
            return try JSONDecoder().decode(T.self, from: data)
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

    private func makeEndpointURL(_ baseURLString: String, path: String) throws -> URL {
        let trimmed = baseURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              components.host != nil else {
            throw InferenceAPIError.invalidBaseURL
        }
        let base = trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
        guard let url = URL(string: base + path) else {
            throw InferenceAPIError.invalidBaseURL
        }
        return url
    }

    private func buildMultipartBody(boundary: String, image: PreparedImage) -> Data {
        var data = Data()
        data.reserveCapacity(image.data.count + 256)
        let header = "--\(boundary)\r\n"
            + "Content-Disposition: form-data; name=\"file\"; filename=\"\(image.filename)\"\r\n"
            + "Content-Type: \(image.contentType)\r\n\r\n"
        data.append(Data(header.utf8))
        data.append(image.data)
        data.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return data
    }

    private func validateHTTPResponse(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else {
            throw InferenceAPIError.invalidResponse
        }
        guard (200...299).contains(http.statusCode) else {
            let parsed = (try? JSONDecoder().decode(ErrorBody.self, from: data))?.detail
            let fallback = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let detail = parsed ?? ((fallback?.isEmpty == false) ? fallback! : "No details")
            throw InferenceAPIError.httpStatus(http.statusCode, detail)
        }
    }
}
