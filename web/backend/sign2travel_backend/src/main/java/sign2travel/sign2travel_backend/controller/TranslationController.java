package sign2travel.sign2travel_backend.controller;

import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import sign2travel.sign2travel_backend.dto.translate.KslToEngRequest;
import sign2travel.sign2travel_backend.dto.translate.KslToEngResponse;
import sign2travel.sign2travel_backend.service.TranslationService;

import java.io.IOException;

@RestController
@RequestMapping("/api/v1/translate")
@RequiredArgsConstructor
public class TranslationController {

    private final TranslationService translationService;

    @PostMapping("/ksl-to-eng")
    public ResponseEntity<KslToEngResponse> kslToEng(@RequestBody KslToEngRequest request) {
        KslToEngResponse response = translationService.kslToEng(request);
        return ResponseEntity.ok(response);
    }

    @PostMapping("/ksl-video-to-eng")
    public ResponseEntity<KslToEngResponse> kslVideoToEng(
            @RequestPart("file") MultipartFile file,
            @RequestPart(value = "sessionId", required = false) String sessionId,
            @RequestPart(value = "scenarioType", required = false) String scenarioType
    ) throws IOException {

        KslToEngResponse response = translationService.kslVideoToEng(
                file,
                sessionId,
                scenarioType
        );
        return ResponseEntity.ok(response);
    }
}
