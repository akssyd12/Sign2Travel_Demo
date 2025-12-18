package sign2travel.sign2travel_backend.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import sign2travel.sign2travel_backend.dto.request.EngToSignRequest;
import sign2travel.sign2travel_backend.dto.response.EngToSignResponse;
import sign2travel.sign2travel_backend.service.EngToSignService;

@RestController
@RequestMapping("/api/v1/translate")
public class EngToSignController {

    private final EngToSignService engToSignService;

    public EngToSignController(EngToSignService engToSignService) {
        this.engToSignService = engToSignService;
    }

    // ✅ ENG → KSL 공식 엔드포인트
    @PostMapping("/eng-to-ksl")
    public ResponseEntity<EngToSignResponse> translate(@RequestBody EngToSignRequest req) {
        EngToSignResponse res = engToSignService.translate(req);
        return ResponseEntity.ok(res);
    }
}
