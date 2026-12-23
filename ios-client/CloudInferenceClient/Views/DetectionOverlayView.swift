import CoreGraphics
import SwiftUI

enum DetectionPalette {
    private static let colors: [Color] = [.green, .orange, .cyan, .pink, .yellow, .mint, .purple]
    static func color(at index: Int) -> Color { colors[index % colors.count] }
}

struct DetectionOverlayView: View {
    let cgImage: CGImage
    let imageMeta: ImageMeta?
    let detections: [Detection]

    var body: some View {
        GeometryReader { geo in
            let imageSize = CGSize(
                width: CGFloat(imageMeta?.width ?? cgImage.width),
                height: CGFloat(imageMeta?.height ?? cgImage.height)
            )
            let fitRect = aspectFitRect(content: imageSize, container: geo.size)
            let scaleX = imageSize.width > 0 ? fitRect.width / imageSize.width : 1
            let scaleY = imageSize.height > 0 ? fitRect.height / imageSize.height : 1

            ZStack(alignment: .topLeading) {
                Image(decorative: cgImage, scale: 1.0, orientation: .up)
                    .resizable()
                    .scaledToFit()
                    .frame(width: geo.size.width, height: geo.size.height)

                ForEach(Array(detections.enumerated()), id: \.offset) { index, det in
                    if det.bbox.count == 4 {
                        detectionBox(det, color: DetectionPalette.color(at: index), fitRect: fitRect, scaleX: scaleX, scaleY: scaleY)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func detectionBox(
        _ det: Detection,
        color: Color,
        fitRect: CGRect,
        scaleX: CGFloat,
        scaleY: CGFloat
    ) -> some View {
        let x1 = fitRect.minX + CGFloat(det.bbox[0]) * scaleX
        let y1 = fitRect.minY + CGFloat(det.bbox[1]) * scaleY
        let width = max(0, CGFloat(det.bbox[2] - det.bbox[0]) * scaleX)
        let height = max(0, CGFloat(det.bbox[3] - det.bbox[1]) * scaleY)
        let labelX = min(max(x1, fitRect.minX), max(fitRect.minX, fitRect.maxX - 96))
        let labelY = y1 >= fitRect.minY + 22 ? y1 - 20 : y1 + 2

        Rectangle()
            .stroke(color, lineWidth: 2.5)
            .frame(width: width, height: height)
            .offset(x: x1, y: y1)

        Text("\(det.label) \(Int((det.confidence * 100).rounded()))%")
            .font(.caption2.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 5)
            .padding(.vertical, 2)
            .background(color, in: RoundedRectangle(cornerRadius: 4))
            .fixedSize()
            .offset(x: labelX, y: labelY)
    }

    private func aspectFitRect(content: CGSize, container: CGSize) -> CGRect {
        guard content.width > 0, content.height > 0,
              container.width > 0, container.height > 0 else {
            return CGRect(origin: .zero, size: container)
        }
        let scale = min(container.width / content.width, container.height / content.height)
        let size = CGSize(width: content.width * scale, height: content.height * scale)
        return CGRect(
            x: (container.width - size.width) / 2,
            y: (container.height - size.height) / 2,
            width: size.width,
            height: size.height
        )
    }
}
