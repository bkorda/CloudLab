import SwiftUI

struct ResultsPanelView: View {
    let result: InferenceResult

    var body: some View {
        VStack(spacing: 16) {
            timingsCard
            detectionsCard
        }
    }

    private var timingsCard: some View {
        let t = result.response.timingsMs
        let overheadMs = max(0.0, result.clientRttMs - Double(t.total))

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Timings & Payload")
                    .font(.headline)
                Spacer()
                Text(result.response.modelVersion)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 110), spacing: 10)], spacing: 10) {
                MetricCard(title: "Client RTT", value: String(format: "%.0f ms", result.clientRttMs))
                MetricCard(title: "Server Total", value: "\(t.total) ms")
                MetricCard(title: "Decode", value: "\(t.decode) ms")
                MetricCard(title: "Inference", value: "\(t.inference) ms")
                MetricCard(title: "Net Overhead", value: String(format: "%.0f ms", overheadMs))
                MetricCard(title: "Payload", value: String(format: "%.1f KB", Double(result.payloadBytes) / 1024.0))
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 12))
    }

    private var detectionsCard: some View {
        let detections = result.response.detections

        return VStack(alignment: .leading, spacing: 8) {
            Text("Detections (\(detections.count))")
                .font(.headline)

            if detections.isEmpty {
                Text("No objects detected above threshold.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(Array(detections.enumerated()), id: \.offset) { index, det in
                    HStack {
                        Circle()
                            .fill(DetectionPalette.color(at: index))
                            .frame(width: 8, height: 8)
                        Text(det.label)
                            .font(.body.weight(.medium))
                        Text(String(format: "%.1f%%", det.confidence * 100.0))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("[\(det.bbox.map(String.init).joined(separator: ", "))]")
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)
                }
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 12))
    }
}

private struct MetricCard: View {
    let title: String
    let value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.monospacedDigit().weight(.semibold))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(.background, in: RoundedRectangle(cornerRadius: 8))
    }
}
