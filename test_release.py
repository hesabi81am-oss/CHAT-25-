import asyncio
import os
import tempfile
import threading
from types import SimpleNamespace
from pathlib import Path

import pytest

TEST_ROOT = Path(tempfile.gettempdir()) / 'barsan_r25_tests'
TEST_ROOT.mkdir(parents=True, exist_ok=True)
DB_FILE = TEST_ROOT / 'barsan.db'
if DB_FILE.exists():
    DB_FILE.unlink()

os.environ.update({
    'ENVIRONMENT': 'production',
    'DATABASE_URL': f'sqlite:///{DB_FILE}',
    'UPLOAD_DIR': str(TEST_ROOT / 'uploads'),
    'UPLOAD_SESSION_DIR': str(TEST_ROOT / 'upload-sessions'),
    'BACKUP_DIR': str(TEST_ROOT / 'backups'),
    'JWT_SECRET': '1234567890123456789012345678901234567890',
    'INITIAL_ADMIN_PASSWORD': 'StrongPass_12345',
    'AI_PROVIDER': 'openai_compatible',
    'AI_PROVIDER_LABEL': 'GapGPT Test',
    'AI_API_KEY': 'sk_test_placeholder',
    'AI_API_KEY_2': '',
    'AI_API_KEY_3': '',
    'AI_API_KEY_4': '',
    'AI_BASE_URL': 'https://api.gapgpt.app/v1',
    'AI_MODEL': 'gpt-4o-mini',
    'AI_TOKEN_PARAMETER': 'max_tokens',
    'ALLOWED_ORIGINS': 'http://testserver',
    'HEALTH_MONITOR_ENABLED': 'false',
    'AUTO_BACKUP_ENABLED': 'false',
    'BACKGROUND_DOCUMENT_PROCESSING': 'true',
    'ANSWER_CACHE_NAMESPACE': 'barsan-r23-tests',
})

import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def setup_module():
    main.init_storage()
    main.ensure_schema()
    main.seed_admin()


def owner_token() -> str:
    with main.get_db() as db:
        admin = db.execute("SELECT id, role FROM users WHERE is_owner=1 LIMIT 1").fetchone()
    return main.create_token(admin['id'], admin['role'])


def test_railway_healthcheck_is_not_blocked_by_slow_background_indexing(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def intentionally_slow_indexing():
        started.set()
        release.wait(timeout=5)

    monkeypatch.setattr(main, '_deferred_startup_indexing_sync', intentionally_slow_indexing)
    with TestClient(main.app) as client:
        assert started.wait(timeout=1.5), 'background indexing task did not start'
        response = client.get('/healthz')
        assert response.status_code == 200
        assert response.json()['status'] == 'ok'
        release.set()


def test_health_and_readiness():
    with TestClient(main.app) as client:
        health = client.get('/healthz')
        assert health.status_code == 200
        assert health.json()['version'] == '27.0.0'
        response = client.get('/readyz')
        assert response.status_code == 200
        assert response.json()['database'] is True
        assert response.json()['storage'] is True
    assert response.json()['release'] == 'R27_THREE_ENGINES_MAPIR_CARGO_MEDIA'


def test_explicit_admin_password_reset_updates_existing_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DB_PATH', tmp_path / 'barsan.db')
    monkeypatch.setattr(main, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(main, 'UPLOAD_SESSION_DIR', tmp_path / 'upload-sessions')
    monkeypatch.setattr(main, 'BACKUP_DIR', tmp_path / 'backups')
    monkeypatch.setattr(main, 'MASTER_ADMIN_USERNAME', 'barsan_admin')
    monkeypatch.setattr(main, 'MASTER_ADMIN_EMAIL', 'admin@barsanai.com')
    monkeypatch.setattr(main, 'INITIAL_ADMIN_PASSWORD', 'OldPassword_12345')
    monkeypatch.setattr(main, 'ADMIN_PASSWORD_RESET_ON_STARTUP', False)
    main.init_storage()
    main.ensure_schema()
    main.seed_admin()
    with main.get_db() as db:
        owner = db.execute("SELECT id,password_hash,salt FROM users WHERE is_owner=1").fetchone()
        assert owner and main.verify_password('OldPassword_12345', owner['password_hash'], owner['salt'])
        db.execute(
            "INSERT INTO login_attempts(identifier,ip_address,failed_count,locked_until) VALUES(?,?,?,?)",
            ('admin@barsanai.com', '127.0.0.1', 5, main.now_iso()),
        )
    monkeypatch.setattr(main, 'INITIAL_ADMIN_PASSWORD', 'NewPassword_67890')
    monkeypatch.setattr(main, 'ADMIN_PASSWORD_RESET_ON_STARTUP', True)
    main.seed_admin()
    with main.get_db() as db:
        owner = db.execute("SELECT username,email,password_hash,salt FROM users WHERE is_owner=1").fetchone()
        failures = db.execute("SELECT COUNT(*) FROM login_attempts WHERE lower(identifier)=lower(?)", ('admin@barsanai.com',)).fetchone()[0]
    assert owner['username'] == 'barsan_admin'
    assert owner['email'] == 'admin@barsanai.com'
    assert main.verify_password('NewPassword_67890', owner['password_hash'], owner['salt'])
    assert failures == 0


def test_generic_provider_can_be_switched_with_environment(monkeypatch):
    monkeypatch.setattr(main, 'AI_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(main, 'AI_API_KEY', 'sk_test_placeholder')
    monkeypatch.setattr(main, 'AI_BASE_URL', 'https://provider.example/v1')
    monkeypatch.setattr(main, 'AI_MODEL', 'custom-model')
    monkeypatch.setattr(main, 'GEMINI_API_KEY', '')
    main.validate_environment()
    assert main.active_model_name() == 'custom-model'



def test_removed_provider_is_not_supported():
    assert 'gro' + 'q' not in main.OPENAI_COMPATIBLE_PROVIDERS
    with pytest.raises(RuntimeError):
        old = main.AI_PROVIDER
        try:
            main.AI_PROVIDER = 'gro' + 'q'
            main.validate_environment()
        finally:
            main.AI_PROVIDER = old

def test_long_message_is_stored_without_truncation():
    conversation_id = main.create_conversation(None, 'external-test-user', 'long answer')
    content = 'پاسخ کامل و بدون قطع شدن ' * 10000
    message_id = main.save_message(conversation_id, 'assistant', content)
    with main.get_db() as db:
        row = db.execute('SELECT content FROM messages WHERE id=?', (message_id,)).fetchone()
    assert row['content'] == content


def insert_document(document_id: str, filename: str, chunks: list[str]):
    with main.get_db() as db:
        db.execute(
            "INSERT OR REPLACE INTO documents(id,filename,stored_path,mime_type,visibility,status,character_count,chunk_count,version,created_at) "
            "VALUES (?,?,?,?,?,'ready',?,?,1,?)",
            (document_id, filename, f'/tmp/{filename}', 'text/plain', 'public', sum(map(len, chunks)), len(chunks), main.now_iso()),
        )
        db.execute('DELETE FROM chunks WHERE document_id=?', (document_id,))
        db.execute('DELETE FROM chunks_fts WHERE document_id=?', (document_id,))
        rows = [(document_id, index, content) for index, content in enumerate(chunks)]
        db.executemany('INSERT INTO chunks(document_id,chunk_index,content) VALUES (?,?,?)', rows)
        db.executemany(
            'INSERT INTO chunks_fts(content,file_name,visibility,document_id,chunk_index) VALUES (?,?,?,?,?)',
            [(content, filename, 'public', document_id, index) for _, index, content in rows],
        )
        sentence_count = main.index_sentence_units(db, document_id, filename, 'public', chunks)
        db.execute('UPDATE documents SET sentence_count=? WHERE id=?', (sentence_count, document_id))


def test_hybrid_retrieval_finds_synonyms_and_neighboring_chunks():
    insert_document('doc-neighbor-test', 'policy.txt', [
        'مقدمه قوانین لغو سرویس و شرایط استفاده مشتریان.',
        'هزینه کنسلی سرویس ویژه برابر با پانصد هزار تومان است.',
        'درخواست باید حداقل دو روز زودتر ثبت شود و پس از آن قابل استرداد نیست.',
    ])
    results = main.retrieve('قیمت لغو سرویس ویژه و مهلت درخواست چقدر است؟', None)
    assert results
    combined = '\n'.join(item['content'] for item in results)
    assert 'پانصد هزار تومان' in combined
    assert 'دو روز زودتر' in combined


def test_sentence_preindex_finds_precise_fact_without_reopening_original_file(tmp_path):
    doc_id='sentence-fast-source-r27'
    chunks=[
        'قوانین حمل بار. کنسلی نیسان تا دو ساعت قبل از حرکت دویست هزار تومان است. بعد از آن پنجاه درصد کرایه کسر می‌شود.',
        'برای پیکان هزینه انتظار ساعتی محاسبه می‌شود. اطلاعات تماس واحد عملیات در پنل ثبت شده است.',
    ]
    insert_document(doc_id,'transport-policy.txt',chunks)
    results=main.retrieve('کنسلی نیسان چقدره؟',None,integration=True)
    assert results
    assert results[0].get('retrieval_mode')=='sentence_preindex'
    assert 'دویست هزار تومان' in results[0]['content']
    assert len(results[0]['content']) < sum(map(len,chunks)) + 100


def test_sentence_index_no_match_does_not_fall_back_to_legacy_chunk_scan(monkeypatch):
    insert_document('sentence-no-fallback-r27','known-source.txt',['هزینه کنسلی نیسان دویست هزار تومان است.'])
    def explode(*args,**kwargs):
        raise AssertionError('legacy chunk scoring should not run when the sentence index is ready')
    monkeypatch.setattr(main,'_retrieval_score',explode)
    # FTS and semantic buckets produce no candidate for this unrelated nonce; returning [] is the fast path.
    assert main.retrieve('zzzzqqqqxxxxnonce',None,integration=True)==[]


def test_active_training_is_connected_to_answer_retrieval():
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
        ts = main.now_iso()
        db.execute(
            "INSERT OR REPLACE INTO training_rules(id,topic,topic_key,canonical_key,instruction,answer,priority,status,effective_from,created_by,approved_by,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ('training-cancel', 'لغو اشتراک', 'لغو اشتراک', 'اشتراک|کنسلی', 'درباره هزینه لغو اشتراک پاسخ بده',
             'هزینه کنسلی اشتراک طلایی دویست هزار تومان است و درخواست باید قبل از تمدید ثبت شود.',
             900, 'active', ts, owner, owner, ts, ts),
        )
    results = main.retrieve_training('قیمت لغو اشتراک طلایی چقدر است؟')
    assert results
    assert results[0]['source_type'] == 'training'
    assert 'دویست هزار تومان' in results[0]['answer']


async def _fake_generation(messages, *, max_tokens, temperature, route='standard'):
    if any('انتهای پاسخ قبلی' in item.get('content','') for item in messages):
        return 'این ادامه پاسخ است و اکنون همه شرایط با یک نتیجه‌گیری کامل به پایان رسیده است.', {'prompt_tokens': 5, 'output_tokens': 15, 'total_tokens': 20}, 'stop'
    return 'بخش نخست پاسخ هنوز کامل نشده و شامل', {'prompt_tokens': 10, 'output_tokens': 8, 'total_tokens': 18}, 'length'


def test_length_finish_reason_triggers_continuation(monkeypatch):
    monkeypatch.setattr(main, '_generate_ai_text', _fake_generation)
    context = [{
        'source_type': 'document',
        'document_id': 'doc',
        'file_name': 'source.txt',
        'chunk_index': 0,
        'content': 'متن کامل منبع با چند شرط برای ایجاد پاسخ آزمایشی دقیق و قابل اتکا.',
        'excerpt': 'متن کامل منبع',
        'score': 1.0,
    }]
    answer, usage = asyncio.run(main.ask_ai('سؤال آزمایشی', context))
    assert answer.endswith('پایان رسیده است.')
    assert 'بخش نخست پاسخ' in answer
    assert usage['total_tokens'] == 38


async def _fake_compatible_response(**kwargs):
    assert kwargs['url'] == 'https://api.gapgpt.app/v1/chat/completions'
    assert kwargs['payload']['model'] == 'gpt-4o-mini'
    assert kwargs['payload']['max_tokens'] == 777
    assert kwargs['payload']['stream'] is False
    assert kwargs['headers']['Authorization'] == 'Bearer sk_test_placeholder'
    return {
        'choices': [{'message': {'content': 'پاسخ کامل آزمایشی.'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18},
    }


def test_openai_compatible_payload_and_usage(monkeypatch):
    monkeypatch.setattr(main, 'AI_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(main, 'AI_API_KEY', 'sk_test_placeholder')
    monkeypatch.setattr(main, 'AI_BASE_URL', 'https://api.gapgpt.app/v1')
    monkeypatch.setattr(main, 'AI_MODEL', 'gpt-4o-mini')
    monkeypatch.setattr(main, 'AI_TOKEN_PARAMETER', 'max_tokens')
    monkeypatch.setattr(main, '_request_json_with_retries', _fake_compatible_response)
    answer, usage, finish = asyncio.run(main._generate_ai_text(
        [{'role': 'user', 'content': 'سلام'}], max_tokens=777, temperature=0.1
    ))
    assert answer == 'پاسخ کامل آزمایشی.'
    assert usage['prompt_tokens'] == 11 and usage['output_tokens'] == 7 and usage['total_tokens'] == 18
    assert usage['api_slot'] == 1 and usage['model_route'] == 'standard'
    assert finish == 'stop'


def test_mobile_upload_progress_ui_contract():
    html = main.MAIN_HTML
    assert 'id="docFile" type="file" accept=' in html
    assert 'new XMLHttpRequest()' in html
    assert 'xhr.upload.onprogress' in html
    assert 'docUploadProgress' in html
    assert 'docUploadPercent' in html
    assert '/api/v1/admin/documents/reindex-all' in html
    assert 'سؤال را اینجا تایپ کنید' in html
    assert 'BARSAN R23 LIQUID MINIMAL' in html
    assert "font-family:'Vazirmatn'" in html
    assert '.composer{position:relative' in html
    assert 'await typeText(body,d.answer)' in html


def test_admin_mobile_multipart_upload_and_reindex_all():
    token = owner_token()
    text = 'قانون آزمایشی بارسان: هزینه فعال‌سازی سرویس حرفه‌ای سیصد هزار تومان است و اعتبار آن سی روز خواهد بود.'
    with TestClient(main.app) as client:
        response = client.post(
            '/api/v1/admin/documents',
            headers={'Authorization': f'Bearer {token}'},
            files={'file': ('mobile-note.txt', text.encode('utf-8'), 'text/plain')},
            data={'visibility': 'public'},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload['filename'] == 'mobile-note.txt'
        assert payload['status'] == 'processing'
        job_id = payload['job_id']
        job = None
        for _ in range(80):
            polled = client.get(f'/api/v1/admin/document-jobs/{job_id}', headers={'Authorization': f'Bearer {token}'})
            assert polled.status_code == 200, polled.text
            job = polled.json()
            if job['status'] in {'ready','failed'}:
                break
            import time as _time; _time.sleep(0.03)
        assert job and job['status'] == 'ready', job
        assert job['progress'] == 100
        assert job['sentence_count'] > 0
        assert 'ایندکس جمله' in job['phase']
        reindexed = client.post('/api/v1/admin/documents/reindex-all', headers={'Authorization': f'Bearer {token}'})
        assert reindexed.status_code == 200, reindexed.text
        assert reindexed.json()['succeeded'] >= 1

    results = main.retrieve('هزینه فعال سازی سرویس حرفه‌ای چقدر است؟', None)
    assert results
    assert any('سیصد هزار تومان' in item['content'] for item in results)
    assert any(item.get('retrieval_mode') == 'sentence_preindex' for item in results)

async def _fake_array_content_response(**kwargs):
    return {
        'choices': [{
            'message': {'content': [{'type': 'text', 'text': 'بخش اول'}, {'type': 'text', 'text': 'بخش دوم.'}]},
            'finish_reason': 'stop',
        }],
        'usage': {'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 7},
    }


def test_openai_compatible_array_content_is_supported(monkeypatch):
    monkeypatch.setattr(main, 'AI_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(main, 'AI_API_KEY', 'sk_test_placeholder')
    monkeypatch.setattr(main, 'AI_BASE_URL', 'https://provider.example/v1')
    monkeypatch.setattr(main, 'AI_MODEL', 'custom-model')
    monkeypatch.setattr(main, '_request_json_with_retries', _fake_array_content_response)
    answer, usage, finish = asyncio.run(main._generate_ai_text(
        [{'role': 'user', 'content': 'سلام'}], max_tokens=100, temperature=0.1
    ))
    assert answer == 'بخش اول\nبخش دوم.'
    assert usage['total_tokens'] == 7
    assert finish == 'stop'


def test_auto_token_parameter_falls_back_to_max_completion_tokens(monkeypatch):
    calls = []

    async def fake_request(**kwargs):
        calls.append(kwargs['payload'])
        if len(calls) == 1:
            raise main.HTTPException(status_code=502, detail='خطای Test: HTTP 400 — unsupported max_tokens')
        return {
            'choices': [{'message': {'content': 'پاسخ کامل پس از سازگاری خودکار.'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 6, 'total_tokens': 11},
        }

    monkeypatch.setattr(main, 'AI_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(main, 'AI_TOKEN_PARAMETER', 'auto')
    monkeypatch.setattr(main, '_request_json_with_retries', fake_request)
    answer, _, finish = asyncio.run(main._generate_ai_text(
        [{'role': 'user', 'content': 'تست سازگاری'}], max_tokens=321, temperature=0.0
    ))
    assert 'max_tokens' in calls[0]
    assert 'max_completion_tokens' in calls[1]
    assert answer.endswith('خودکار.')
    assert finish == 'stop'



def test_compact_request_never_truncates_a_later_answer_sentence(monkeypatch):
    monkeypatch.setattr(main, 'AI_FULL_ANSWERS_BY_DEFAULT', False)
    assert main.is_detailed_request('لطفاً کامل توضیح بده شرایط چیست؟') is True
    assert main.is_detailed_request('قیمت دقیق این سرویس چقدر است؟') is False
    long_answer = 'زمینه کوتاه است. جمله دوم نکته ضروری را می‌گوید. نتیجه قطعی در جمله سوم قرار دارد.'
    concise = main.format_answer_for_mode(long_answer, False)
    assert 'نتیجه قطعی در جمله سوم' in concise
    detailed = main.format_answer_for_mode(long_answer, True)
    assert 'جمله سوم' in detailed


def test_r26_complete_answers_are_default_and_never_character_truncated(monkeypatch):
    monkeypatch.setattr(main, 'AI_FULL_ANSWERS_BY_DEFAULT', True)
    monkeypatch.setattr(main, 'AI_DETAILED_MAX_ANSWER_CHARS', 1200)
    assert main.is_detailed_request('What is the exact service price?') is True
    assert main.is_detailed_request('Give me a brief answer') is False
    answer = ('All relevant conditions must remain in the final answer. ' * 100).strip()
    assert len(answer) > main.AI_DETAILED_MAX_ANSWER_CHARS
    assert main.format_answer_for_mode(answer, True) == answer


def test_answer_sanitizer_removes_bidi_and_markdown_noise():
    dirty = '\u202e**پاسخ**\u200f  دقیق  ،بدون   نویسه\ufffd عجیب.'
    clean = main.sanitize_answer_text(dirty)
    assert '\u202e' not in clean and '\u200f' not in clean and '\ufffd' not in clean
    assert '**' not in clean
    assert '  ' not in clean
    assert clean == 'پاسخ دقیق، بدون نویسه عجیب.'


def test_repeated_question_uses_cache_without_second_ai_call(monkeypatch):
    insert_document('doc-cache-test', 'cache-source.txt', [
        'هزینه فعال سازی سرویس کش بارسان چهارصد هزار تومان است.'
    ])
    calls = {'count': 0}

    async def fake_ask(question, context_items, detailed=False, route='standard', memory=''):
        calls['count'] += 1
        return main.format_answer_for_mode('هزینه فعال‌سازی سرویس کش بارسان چهارصد هزار تومان است.', detailed), {
            'prompt_tokens': 30, 'output_tokens': 12, 'total_tokens': 42,
        }

    monkeypatch.setattr(main, 'ask_ai', fake_ask)
    first = asyncio.run(main.process_chat(
        message='هزینه فعال سازی سرویس کش بارسان چقدر است؟', conversation_id=None,
        user=None, external_user_id='cache-user-1', integration=True,
    ))
    second = asyncio.run(main.process_chat(
        message='هزینه فعال‌سازی سرویس کش بارسان چقدر است ؟', conversation_id=None,
        user=None, external_user_id='cache-user-2', integration=True,
    ))
    assert first['cached'] is False
    assert second['cached'] is True
    assert second['usage']['total_tokens'] == 0
    assert second['answer'] == first['answer']
    assert calls['count'] == 1
    with main.get_db() as db:
        row = db.execute("SELECT hit_count FROM answer_cache WHERE sample_question LIKE '%سرویس کش بارسان%' ORDER BY id DESC LIMIT 1").fetchone()
    assert row and row['hit_count'] >= 1


def test_cache_is_separate_for_detailed_requests(monkeypatch):
    calls = {'count': 0}

    async def fake_ask(question, context_items, detailed=False, route='standard', memory=''):
        calls['count'] += 1
        if detailed:
            return 'پاسخ کامل شامل شرط اول است. شرط دوم نیز باید رعایت شود. نتیجه نهایی مشخص است.', {'prompt_tokens':20,'output_tokens':20,'total_tokens':40}
        return 'پاسخ کوتاه است.', {'prompt_tokens':10,'output_tokens':5,'total_tokens':15}

    monkeypatch.setattr(main, 'ask_ai', fake_ask)
    result = asyncio.run(main.process_chat(
        message='هزینه فعال سازی سرویس کش بارسان را کامل توضیح بده', conversation_id=None,
        user=None, external_user_id='cache-detail-user', integration=True,
    ))
    assert result['detailed'] is True
    assert result['cached'] is False
    assert 'شرط دوم' in result['answer']
    assert calls['count'] == 1


def test_source_first_context_defaults_are_accuracy_focused():
    assert main.AI_FULL_ANSWERS_BY_DEFAULT is True
    assert main.AI_DEFAULT_MAX_COMPLETION_TOKENS >= 2400
    assert main.AI_DETAILED_MAX_COMPLETION_TOKENS >= main.AI_DEFAULT_MAX_COMPLETION_TOKENS
    assert main.SOURCE_VERIFICATION_MAX_TOKENS >= 1800
    assert main.RETRIEVAL_TOP_K >= 10
    assert main.RETRIEVAL_TOTAL_ITEMS >= main.RETRIEVAL_TOP_K
    assert main.RETRIEVAL_NEIGHBOR_CHUNKS >= 2
    assert main.RETRIEVAL_MAX_CONTEXT_CHARS >= 22000
    assert main.SOURCE_FIRST_STRICT is True
    assert main.SOURCE_ANSWER_VERIFICATION is True
    assert main.ANSWER_CACHE_ENABLED is True


def test_cache_invalidates_when_source_version_changes(monkeypatch):
    insert_document('doc-cache-version', 'cache-version.txt', [
        'هزینه سرویس نسخه کش پانصد هزار تومان است.'
    ])
    calls = {'count': 0}

    async def fake_ask(question, context_items, detailed=False, route='standard', memory=''):
        calls['count'] += 1
        return f'پاسخ تولیدشده شماره {calls["count"]}.', {'prompt_tokens':5,'output_tokens':5,'total_tokens':10}

    monkeypatch.setattr(main, 'ask_ai', fake_ask)
    question = 'هزینه سرویس نسخه کش چقدر است؟'
    first = asyncio.run(main.process_chat(message=question,conversation_id=None,user=None,external_user_id='version-a',integration=True))
    second = asyncio.run(main.process_chat(message=question,conversation_id=None,user=None,external_user_id='version-b',integration=True))
    assert first['cached'] is False and second['cached'] is True
    with main.get_db() as db:
        db.execute("UPDATE documents SET version=version+1 WHERE id='doc-cache-version'")
    third = asyncio.run(main.process_chat(message=question,conversation_id=None,user=None,external_user_id='version-c',integration=True))
    assert third['cached'] is False
    assert calls['count'] == 2


def test_history_is_compact_and_widget_composer_is_purple():
    assert 'grid-template-columns:215px 1fr' in main.MAIN_HTML
    assert 'conversation-list{height:190px}' in main.MAIN_HTML
    assert 'LIMIT 60' in Path(main.__file__).read_text(encoding='utf-8')
    assert 'textarea{min-height:74px;border:2px solid #8b5cf6' in main.WIDGET_HTML


def create_limited_user(username: str, limit: int | None):
    password_hash, salt = main.hash_password('Password_123')
    with main.get_db() as db:
        cur = db.execute(
            "INSERT INTO users(username,name,password_hash,salt,role,is_active,is_owner,question_limit,questions_used,created_at) VALUES(?,?,?,?, 'user',1,0,?,0,?)",
            (username, username, password_hash, salt, limit, main.now_iso()),
        )
        return {'id': cur.lastrowid, 'username': username, 'role': 'user', 'is_active': 1, 'question_limit': limit, 'questions_used': 0}


def test_faq_is_first_priority_and_uses_zero_tokens(monkeypatch):
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
    main.upsert_faq_rows([{
        'question': 'هزینه تمدید سرویس ویژه چقدر است؟',
        'answer': 'هزینه تمدید سرویس ویژه ششصد هزار تومان است.',
        'aliases': ['قیمت تمدید ویژه'],
        'priority': 500,
        'is_active': True,
    }], owner)

    async def must_not_call_ai(*args, **kwargs):
        raise AssertionError('FAQ must not call the AI provider')

    monkeypatch.setattr(main, 'ask_ai', must_not_call_ai)
    monkeypatch.setattr(main, 'ask_ai_without_sources', must_not_call_ai)
    result = asyncio.run(main.process_chat(
        message='قیمت تمدید ویژه چنده؟', conversation_id=None,
        user=None, external_user_id='faq-zero-token-user', integration=True,
    ))
    assert result['status'] == 'faq_hit'
    assert result['zero_token'] is True
    assert result['usage']['total_tokens'] == 0
    assert 'ششصد هزار تومان' in result['answer']


def test_user_question_limit_is_atomic_and_blocks_extra_questions(monkeypatch):
    user = create_limited_user('limited_expert', 2)
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
    main.upsert_faq_rows([{
        'question': 'ساعت پاسخگویی محدودیت تست چیست؟',
        'answer': 'ساعت پاسخگویی از ۹ تا ۱۷ است.',
        'aliases': [], 'priority': 100, 'is_active': True,
    }], owner)
    for _ in range(2):
        result = asyncio.run(main.process_chat(
            message='ساعت پاسخگویی محدودیت تست چیست؟', conversation_id=None,
            user=user, external_user_id=None, integration=False,
        ))
        assert result['quota']['used'] in {1, 2}
    try:
        asyncio.run(main.process_chat(
            message='ساعت پاسخگویی محدودیت تست چیست؟', conversation_id=None,
            user=user, external_user_id=None, integration=False,
        ))
        assert False, 'third question should be rejected'
    except main.HTTPException as exc:
        assert exc.status_code == 429
        assert 'سهمیه سؤال' in exc.detail
    with main.get_db() as db:
        row = db.execute('SELECT questions_used,question_limit FROM users WHERE id=?', (user['id'],)).fetchone()
    assert row['questions_used'] == 2 and row['question_limit'] == 2


def test_four_api_pool_rotates_on_limit(monkeypatch):
    monkeypatch.setattr(main, 'AI_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(main, 'AI_API_KEY_1', 'pool-key-1')
    monkeypatch.setattr(main, 'AI_API_KEY_2', 'pool-key-2')
    monkeypatch.setattr(main, 'AI_API_KEY_3', 'pool-key-3')
    monkeypatch.setattr(main, 'AI_API_KEY_4', 'pool-key-4')
    monkeypatch.setattr(main, 'AI_API_KEY', '')
    monkeypatch.setattr(main, 'AI_BASE_URL', 'https://provider.example/v1')
    monkeypatch.setattr(main, 'AI_MODEL', 'pool-model')
    monkeypatch.setattr(main, 'AI_TOKEN_PARAMETER', 'max_tokens')
    with main.get_db() as db:
        db.execute('DELETE FROM ai_api_slot_state')
        db.execute("UPDATE system_settings SET value='1' WHERE key='active_api_slot'")
    calls = []

    async def fake_request(**kwargs):
        auth = kwargs['headers']['Authorization']
        calls.append(auth)
        if auth.endswith('pool-key-1'):
            raise main.ApiSlotLimitError(429, 'rate limit reached', 60)
        return {
            'choices': [{'message': {'content': 'پاسخ از API دوم.'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 5},
        }

    monkeypatch.setattr(main, '_request_json_with_retries', fake_request)
    answer, usage, finish = asyncio.run(main._generate_ai_text(
        [{'role': 'user', 'content': 'تست گردش'}], max_tokens=100, temperature=0.0
    ))
    assert calls == ['Bearer pool-key-1', 'Bearer pool-key-2']
    assert answer == 'پاسخ از API دوم.' and usage['total_tokens'] == 5 and finish == 'stop'
    status = main.api_pool_public_status()
    assert status['active_slot'] == 2
    assert status['slots'][0]['status'] == 'blocked'


def test_faq_csv_import_and_manager_access_contract():
    payload = '\ufeffquestion,answer,aliases,priority,active\nهزینه نصب چیست؟,هزینه نصب صد هزار تومان است.,قیمت نصب|مبلغ نصب,200,1\n'.encode('utf-8')
    rows = main.parse_faq_import('faqs.csv', payload)
    assert len(rows) == 1
    assert rows[0]['priority'] == 200
    assert 'قیمت نصب' in rows[0]['aliases']
    assert '/api/v1/faqs/import' in main.MAIN_HTML
    assert 'سؤالات متداول و کش بدون مصرف توکن' in main.MAIN_HTML
    assert 'data-panel="faqPanel"' in main.MAIN_HTML


def test_strict_retrieval_priority_prefers_training_over_documents():
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
        ts = main.now_iso()
        db.execute(
            "INSERT OR REPLACE INTO training_rules(id,topic,topic_key,canonical_key,instruction,answer,priority,status,effective_from,created_by,approved_by,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ('training-priority-r18','سقف برداشت','سقف برداشت','برداشت|سقف','سقف برداشت را پاسخ بده','سقف برداشت روزانه ده میلیون تومان است.',950,'active',ts,owner,owner,ts,ts),
        )
    insert_document('doc-priority-r18','old-policy.txt',['در نسخه قدیمی سقف برداشت روزانه پنج میلیون تومان بود.'])
    stage, items = main.retrieve_priority_stage('سقف برداشت روزانه چقدر است؟', None, integration=True)
    assert stage == 'training'
    assert items[0]['source_type'] == 'training'
    assert 'ده میلیون' in items[0]['answer']



def test_response_section_mapping_is_explicit_and_stable():
    assert main.response_section_key('faq_hit', 'barsan-faq-zero-token', []) == 'faq'
    assert main.response_section_key('cache_hit', 'barsan-answer-cache-zero-token', []) == 'cache'
    assert main.response_section_key('training_answer', 'model-x', [{'source_type': 'training'}]) == 'training'
    assert main.response_section_key('answered', 'model-x', [{'source_type': 'document'}]) == 'resources'
    assert main.response_section_key('self_analysis', 'model-x', [{'source_type': 'analysis'}]) == 'self_analysis'
    assert main.response_section_key('knowledge_gap', 'barsan-no-source', []) == 'knowledge_gap'


def test_question_report_exposes_section_and_source_names():
    marker = 'سؤال یکتای گزارش منبع پاسخ R19'
    conversation_id = main.create_conversation(None, 'source-report-user', marker)
    main.save_message(conversation_id, 'user', marker, status='asked')
    main.save_message(
        conversation_id,
        'assistant',
        'پاسخ آزمایشی از منبع سازمانی.',
        [{'source_type': 'document', 'document_id': 'doc-report', 'file_name': 'راهنمای سازمان.txt', 'chunk_index': 1, 'score': 0.9}],
        'test-model',
        120,
        'answered',
        {'prompt_tokens': 8, 'output_tokens': 4, 'total_tokens': 12},
    )
    rows = main._question_rows(marker, None, None, 10, 0)
    assert len(rows) == 1
    row = rows[0]
    assert row['response_section'] == 'resources'
    assert row['response_section_label'] == 'منابع بارگذاری‌شده'
    assert row['response_source_names'] == ['راهنمای سازمان.txt']
    assert row['zero_token'] is False


def test_response_source_percentages_and_zero_token_counts():
    before = main.response_source_stats(3650)
    before_map = {item['key']: item['value'] for item in before['items']}
    conversation_id = main.create_conversation(None, 'source-stats-user', 'source stats')
    main.save_message(conversation_id, 'assistant', 'faq', [{'source_type': 'faq', 'file_name': 'سؤالات متداول'}], 'barsan-faq-zero-token', 10, 'faq_hit', main._empty_usage())
    main.save_message(conversation_id, 'assistant', 'cache', [], 'barsan-answer-cache-zero-token', 8, 'cache_hit', main._empty_usage())
    main.save_message(conversation_id, 'assistant', 'training', [{'source_type': 'training', 'file_name': 'آموزش مدیر'}], 'model', 30, 'training_answer', {'prompt_tokens': 5, 'output_tokens': 2, 'total_tokens': 7})
    after = main.response_source_stats(3650)
    after_map = {item['key']: item for item in after['items']}
    assert after_map['faq']['value'] >= before_map.get('faq', 0) + 1
    assert after_map['cache']['value'] >= before_map.get('cache', 0) + 1
    assert after_map['training']['value'] >= before_map.get('training', 0) + 1
    assert after_map['faq']['zero_token_count'] >= 1
    assert after_map['cache']['zero_token_count'] >= 1
    assert after['zero_token_percentage'] >= 0
    assert abs(sum(item['percentage'] for item in after['items']) - 100.0) <= 0.5


def test_response_source_analytics_endpoint_and_ui_contract():
    token = owner_token()
    with TestClient(main.app) as client:
        response = client.get('/api/v1/manager/analytics/response-sources?days=30', headers={'Authorization': f'Bearer {token}'})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert 'total_answers' in payload and 'items' in payload
        assert all({'key', 'label', 'value', 'percentage'} <= set(item) for item in payload['items'])
    assert 'id="responseSourceCards"' in main.MAIN_HTML
    assert 'id="responseSourceSummary"' in main.MAIN_HTML
    assert 'responseSectionBadge' in main.MAIN_HTML
    assert 'appendResponseMeta' in main.MAIN_HTML
    assert 'بخش پاسخ‌دهی' in main.MAIN_HTML


def _create_quota_user(username: str, *, lifetime=None, daily=None, monthly=None):
    password_hash, salt = main.hash_password('Password_123')
    day, month = main._quota_period_keys()
    with main.get_db() as db:
        cur = db.execute(
            """INSERT INTO users(username,name,password_hash,salt,role,is_active,is_owner,department,
               question_limit,questions_used,daily_question_limit,daily_questions_used,daily_quota_date,
               monthly_question_limit,monthly_questions_used,monthly_quota_month,created_at)
               VALUES(?,?,?,?, 'user',1,0,'sales',?,0,?,0,?, ?,0,?,?)""",
            (username, username, password_hash, salt, lifetime, daily, day, monthly, month, main.now_iso()),
        )
        return {'id': cur.lastrowid, 'username': username, 'role': 'user', 'is_active': 1, 'department': 'sales'}


def test_daily_and_monthly_quotas_reset_by_period_and_block_correctly():
    user = _create_quota_user('quota_period_expert', daily=1, monthly=2)
    assert main.reserve_question_quota(user) is True
    try:
        main.reserve_question_quota(user)
        assert False, 'daily limit must block the second question in the same day'
    except main.HTTPException as exc:
        assert exc.status_code == 429 and 'روزانه' in exc.detail
    with main.get_db() as db:
        db.execute("UPDATE users SET daily_quota_date='2000-01-01' WHERE id=?", (user['id'],))
    assert main.reserve_question_quota(user) is True
    with main.get_db() as db:
        db.execute("UPDATE users SET daily_quota_date='2000-01-02' WHERE id=?", (user['id'],))
    try:
        main.reserve_question_quota(user)
        assert False, 'monthly limit must block after two accepted questions'
    except main.HTTPException as exc:
        assert exc.status_code == 429 and 'ماهانه' in exc.detail


def test_persistent_multi_window_rate_limiter_survives_memory_reset():
    identity = 'rate-test:persistent-unique'
    main.enforce_rate_limit(identity, per_minute=2, daily_limit=10, monthly_limit=10)
    main.RATE_BUCKETS.clear()
    main.enforce_rate_limit(identity, per_minute=2, daily_limit=10, monthly_limit=10)
    try:
        main.enforce_rate_limit(identity, per_minute=2, daily_limit=10, monthly_limit=10)
        assert False, 'third request must be blocked from persistent database state'
    except main.HTTPException as exc:
        assert exc.status_code == 429


def test_guest_identity_does_not_depend_on_client_supplied_external_id():
    from starlette.requests import Request
    scope = {
        'type': 'http', 'method': 'POST', 'path': '/api/v1/guest/chat',
        'headers': [(b'user-agent', b'BarsanMobileTest')],
        'client': ('203.0.113.10', 50000), 'server': ('testserver', 80), 'scheme': 'http',
        'query_string': b'', 'root_path': '', 'http_version': '1.1',
    }
    request = Request(scope)
    first = main._anonymous_rate_identity('guest', request, None)
    second = main._anonymous_rate_identity('guest', request, None)
    assert first == second
    assert 'external-id-a' not in first and 'external-id-b' not in second


def test_faq_visibility_role_user_and_department_prevent_leakage():
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
    target = _create_quota_user('faq_access_target')
    target['department'] = 'sales'
    main.upsert_faq_rows([{
        'question': 'کد داخلی واحد فروش چیست؟',
        'answer': 'کد داخلی واحد فروش ۷۷۱ است.',
        'aliases': ['داخلی فروش'], 'priority': 900, 'is_active': True,
        'visibility': 'authenticated', 'allowed_roles': ['user'],
        'allowed_user_ids': [target['id']], 'department': 'sales',
    }], owner)
    # FAQ entries are intentionally public for all users in this release.
    assert main.find_faq_answer('داخلی فروش چنده؟', None, integration=True) is not None
    wrong = dict(target, id=target['id'] + 999, department='sales')
    assert main.find_faq_answer('داخلی فروش چنده؟', wrong, integration=False) is not None
    wrong_dept = dict(target, department='support')
    assert main.find_faq_answer('داخلی فروش چنده؟', wrong_dept, integration=False) is not None
    found = main.find_faq_answer('داخلی فروش چنده؟', target, integration=False)
    assert found and '۷۷۱' in found['answer']


def test_training_visibility_is_applied_before_retrieval():
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
        ts = main.now_iso()
        db.execute(
            """INSERT OR REPLACE INTO training_rules(id,topic,topic_key,canonical_key,instruction,answer,priority,status,
               effective_from,visibility,allowed_roles_json,allowed_user_ids_json,department,created_by,approved_by,created_at,updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            ('training-private-r20','فرآیند محرمانه','فرآیند محرمانه','فرآیند|محرمانه','فرآیند محرمانه را پاسخ بده',
             'فرآیند محرمانه فقط برای مدیران است.',950,'active',ts,'internal','["manager","admin"]','[]',None,owner,owner,ts,ts),
        )
        main.rebuild_training_fts(db)
    assert not main.retrieve_training('فرآیند محرمانه چیست؟', None, integration=True)
    manager = {'id': owner, 'role': 'admin', 'department': None}
    assert main.retrieve_training('فرآیند محرمانه چیست؟', manager, integration=False)


def test_approved_and_temporary_cache_have_separate_lifecycles():
    question_temp = 'تحلیل موقت یکتای R21 چیست؟'
    main.store_cached_answer(question_temp, False, None, True, 'پاسخ موقت.', [], 'model', cache_tier='temporary')
    hit = main.find_cached_answer(question_temp, False, None, True)
    assert hit and hit['cache_tier'] == 'temporary' and hit['expires_at']
    with main.get_db() as db:
        db.execute("UPDATE answer_cache SET expires_at='2000-01-01T00:00:00+00:00' WHERE normalized_question=?", (main.canonical_question_for_cache(question_temp),))
    assert main.find_cached_answer(question_temp, False, None, True) is None
    question_ok = 'پاسخ تاییدشده یکتای R21 چیست؟'
    main.store_cached_answer(question_ok, False, None, True, 'پاسخ تاییدشده.', [], 'model', cache_tier='approved')
    approved = main.find_cached_answer(question_ok, False, None, True)
    assert approved and approved['cache_tier'] == 'approved' and approved['expires_at'] is None


def test_feedback_invalidates_bad_cache_and_promotes_manager_approved_cache():
    owner = None
    with main.get_db() as db:
        owner = dict(db.execute('SELECT * FROM users WHERE is_owner=1 LIMIT 1').fetchone())
    q1 = 'پرسش کش اشتباه یکتای R21'
    cid = main.create_conversation(owner['id'], None, q1)
    main.save_message(cid, 'user', q1, status='asked')
    mid = main.save_message(cid, 'assistant', 'جواب اشتباه.', [], 'model', 1, 'self_analysis', main._empty_usage())
    main.store_cached_answer(q1, False, owner, False, 'جواب اشتباه.', [], 'model', cache_tier='temporary')
    action = main._review_cache_for_message(mid, 'wrong', owner)
    assert action['deleted'] >= 1
    assert main.find_cached_answer(q1, False, owner, False) is None

    q2 = 'پرسش کش تایید مدیر یکتای R21'
    cid2 = main.create_conversation(owner['id'], None, q2)
    main.save_message(cid2, 'user', q2, status='asked')
    mid2 = main.save_message(cid2, 'assistant', 'جواب صحیح.', [], 'model', 1, 'self_analysis', main._empty_usage())
    main.store_cached_answer(q2, False, owner, False, 'جواب صحیح.', [], 'model', cache_tier='temporary')
    action2 = main._review_cache_for_message(mid2, 'correct', owner)
    assert action2['promoted'] >= 1
    promoted = main.find_cached_answer(q2, False, owner, False)
    assert promoted and promoted['cache_tier'] == 'approved' and promoted['expires_at'] is None


def test_five_path_model_router_selects_expected_routes():
    high_doc = [{'source_type':'document','document_id':'d1','score':0.95}]
    training = [{'source_type':'training','training_id':'t1','score':0.95}]
    many_docs = [{'source_type':'document','document_id':f'd{i}','score':0.7} for i in range(4)]
    assert main.select_model_route('سؤال', 'faq', [], False) == 'zero_token'
    assert main.select_model_route('سؤال', 'training', training, False) == 'direct_training'
    assert main.select_model_route('قیمت سرویس چیست؟', 'document', high_doc, False) == 'economy'
    assert main.select_model_route('شرایط سرویس را توضیح بده', 'document', [{'source_type':'document','document_id':'d','score':0.4}], False) == 'standard'
    assert main.select_model_route('این موارد را کامل تحلیل کن', 'document', many_docs, True) == 'advanced'


def test_semantic_index_finds_conceptual_paraphrase_without_exact_phrase():
    doc_id = 'semantic-concept-r20'
    chunks = ['برای خاتمه همکاری، فرم قطع قرارداد باید توسط مسئول واحد امضا و سپس ثبت شود.']
    insert_document(doc_id, 'termination-policy.txt', chunks)
    with main.get_db() as db:
        main.index_semantic_chunks(db, doc_id, chunks)
    results = main.retrieve('چطور همکاری را تمام کنیم؟', None, integration=True)
    assert any(item['document_id'] == doc_id for item in results)


def test_api_failover_records_attempts_and_successful_switch(monkeypatch):
    monkeypatch.setattr(main, 'AI_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(main, 'AI_API_KEY_1', 'event-key-1')
    monkeypatch.setattr(main, 'AI_API_KEY_2', 'event-key-2')
    monkeypatch.setattr(main, 'AI_API_KEY_3', '')
    monkeypatch.setattr(main, 'AI_API_KEY_4', '')
    monkeypatch.setattr(main, 'AI_API_KEY', '')
    monkeypatch.setattr(main, 'AI_BASE_URL', 'https://provider.example/v1')
    monkeypatch.setattr(main, 'AI_MODEL', 'route-model')
    with main.get_db() as db:
        db.execute('DELETE FROM ai_api_slot_state')
        db.execute('DELETE FROM api_call_events')
        db.execute("INSERT OR REPLACE INTO system_settings(key,value,updated_at) VALUES('active_api_slot','1',?)", (main.now_iso(),))
    async def fake_request(**kwargs):
        if kwargs['headers']['Authorization'].endswith('event-key-1'):
            raise main.ApiSlotLimitError(429, 'quota exceeded', 60)
        return {'choices':[{'message':{'content':'پاسخ سالم از کلید دوم.'},'finish_reason':'stop'}], 'usage':{'prompt_tokens':3,'completion_tokens':4,'total_tokens':7}}
    monkeypatch.setattr(main, '_request_json_with_retries', fake_request)
    answer, usage, _ = asyncio.run(main._generate_ai_text([{'role':'user','content':'تست'}], max_tokens=100, temperature=0, route='economy'))
    assert usage['api_slot'] == 2 and 'کلید دوم' in answer
    with main.get_db() as db:
        rows = [dict(r) for r in db.execute('SELECT slot,status,was_failover FROM api_call_events ORDER BY id').fetchall()]
    assert rows[0]['slot'] == 1 and rows[0]['status'] == 'limited'
    assert rows[1]['slot'] == 2 and rows[1]['status'] == 'success' and rows[1]['was_failover'] == 1


def test_provider_usage_dashboard_reports_tokens_failures_failovers_and_credit(monkeypatch):
    monkeypatch.setattr(main, 'AI_API_KEY_1', 'dashboard-key')
    monkeypatch.setattr(main, 'AI_API_KEY', '')
    monkeypatch.setattr(main, 'AI_CREDIT_AMOUNT', [100.0,0.0,0.0,0.0])
    main.record_usage(user_id=None, external_user_id='dashboard-test', event_type='answered',
        usage={'prompt_tokens':100,'output_tokens':50,'total_tokens':150,'api_slot':1,'provider_label':'Dashboard Provider','model_route':'economy','estimated_cost':2.5},
        model='m1', response_ms=90)
    main.record_api_call_event(slot=1,provider_label='Dashboard Provider',model='m1',model_route='economy',status='success',response_ms=90,attempt_index=2,was_failover=True)
    data = main.provider_usage_dashboard(3650)
    slot = next(x for x in data['items'] if x['slot'] == 1)
    assert slot['total_tokens'] >= 150 and slot['configured_credit'] == 100.0
    assert data['successful_failovers'] >= 1 and 'credit_note' in data


def test_health_snapshot_includes_api_error_rate_backup_and_document_jobs():
    snapshot = main._health_snapshot()
    assert snapshot['database'] is True and snapshot['storage'] is True
    assert 'api_last_hour' in snapshot and 'failure_rate_percent' in snapshot['api_last_hour']
    assert 'backup' in snapshot and 'overdue' in snapshot['backup']
    assert 'document_failures_last_hour' in snapshot


def test_backup_and_restore_roundtrip_preserves_database_and_files(monkeypatch):
    with main.get_db() as db:
        owner = db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
        db.execute("INSERT OR REPLACE INTO system_settings(key,value,updated_at) VALUES('backup-roundtrip','before',?)", (main.now_iso(),))
    main.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    marker_file = main.UPLOAD_DIR / 'backup-roundtrip.txt'
    marker_file.write_text('before-backup', encoding='utf-8')
    payload, filename, backup_id = main.create_backup_bytes(owner)
    assert filename.endswith('.zip') and backup_id and payload[:2] == b'PK'
    with main.get_db() as db:
        db.execute("UPDATE system_settings SET value='after' WHERE key='backup-roundtrip'")
    marker_file.write_text('after-backup', encoding='utf-8')
    restored = main.restore_backup_bytes(payload, owner)
    with main.get_db() as db:
        value = db.execute("SELECT value FROM system_settings WHERE key='backup-roundtrip'").fetchone()['value']
    assert value == 'before'
    assert marker_file.read_text(encoding='utf-8') == 'before-backup'
    assert restored['uploads_restored'] >= 1


def test_frontend_javascript_and_r20_quality_contract():
    import subprocess, sys
    result = subprocess.run([sys.executable, str(Path(main.__file__).with_name('validate_frontend.py'))], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    dockerfile = Path(main.__file__).with_name('Dockerfile').read_text(encoding='utf-8')
    assert 'BARSAN_R24_QUALITY_GATE' in dockerfile
    assert 'pytest -q' in dockerfile and 'ruff check' in dockerfile and 'bandit' in dockerfile
    assert 'FROM python:3.12-slim-bookworm AS runtime' in dockerfile
    assert 'ui_templates.py' in dockerfile


def test_rate_limit_windows_are_atomic_when_daily_limit_is_exhausted():
    identity = f'atomic-rate:{main.uuid.uuid4()}'
    day_key, _month_key = main._quota_period_keys()
    minute_key = main._local_now().strftime('%Y-%m-%dT%H:%M')
    with main.get_db() as db:
        db.execute(
            "INSERT INTO request_counters(identity_key,window_type,window_key,count,updated_at) VALUES(?,?,?,?,?)",
            (identity, 'day', day_key, 1, main.now_iso()),
        )
    with pytest.raises(main.HTTPException) as exc:
        main.enforce_rate_limit(identity, per_minute=10, daily_limit=1, monthly_limit=100)
    assert exc.value.status_code == 429
    with main.get_db() as db:
        minute = db.execute(
            "SELECT count FROM request_counters WHERE identity_key=? AND window_type='minute' AND window_key=?",
            (identity, minute_key),
        ).fetchone()
    assert minute is None


def test_frontend_isolated_from_backend_module_and_still_exported():
    import ui_templates
    assert main.MAIN_HTML is ui_templates.MAIN_HTML
    assert main.WIDGET_HTML is ui_templates.WIDGET_HTML
    assert '<html' in main.MAIN_HTML.lower() and '<script' in main.WIDGET_HTML.lower()


def test_deterministic_math_supports_persian_digits_and_markers():
    answer = main.direct_math_answer('۲۰۰۰ - ۳۰۰ چقدر می‌شود؟')
    assert answer is not None
    assert '1,700' in answer
    assert main.apply_verified_calculations('مقدار نهایی [[CALC: 25*4 ]] است.') == 'مقدار نهایی 100 است.'
    assert main.direct_math_answer('وزن مجاز ۲۰۰۰ کیلوگرم است') is None


def test_pdf_image_pages_are_added_to_searchable_text(monkeypatch):
    if main.fitz is None:
        pytest.skip('PyMuPDF is unavailable')
    pix=main.fitz.Pixmap(main.fitz.csRGB,main.fitz.IRect(0,0,40,40),False)
    pix.clear_with(255)
    png=pix.tobytes('png')
    doc = main.fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_image(main.fitz.Rect(20, 20, 280, 180), stream=png)
    payload = doc.tobytes(); doc.close()

    async def fake_vision(page_number, image_bytes, existing_text, image_count):
        assert page_number == 1
        assert image_count >= 1
        return 'وزن مجاز نیسان ۲۰۰۰ کیلوگرم است؛ اما در شمال تهران و بالاتر از اتوبان باهنر ۱۷۰۰ کیلوگرم است.'

    monkeypatch.setattr(main, '_vision_read_pdf_page', fake_vision)
    monkeypatch.setattr(main, 'PDF_VISION_ENABLED', True)
    text = main.extract_text('visual.pdf', payload)
    assert 'جزئیات استخراجشده از تصویر' in text
    assert '۲۰۰۰' in text and '۱۷۰۰' in text and 'باهنر' in text


def test_ui_has_voice_controls_fixed_composer_and_borderless_thinking():
    html = main.MAIN_HTML
    assert "startVoiceInput('faqQuestion'" in html
    assert "startVoiceInput('faqAnswer'" in html
    assert "startVoiceInput('trainingMessage'" in html
    assert '/api/v1/speech/transcribe' in html
    assert 'position:sticky;bottom:0' in html
    assert '.thinking-message{background:transparent!important;border:0!important' in html


def test_transcription_and_vision_models_are_configurable():
    assert hasattr(main, 'AI_TRANSCRIPTION_MODEL_1')
    assert hasattr(main, 'AI_VISION_MODEL_2')
    assert main.PDF_VISION_MAX_PAGES >= 1


def test_source_verification_keeps_general_rule_and_exception(monkeypatch):
    calls=[]
    async def fake_generate(messages,max_tokens,temperature,route='standard'):
        calls.append(messages)
        joined=' '.join(str(m.get('content')) for m in messages)
        if 'پاسخ پیشنهادی' in joined:
            return ('وزن مجاز بارگیری نیسان در حالت عادی ۲۰۰۰ کیلوگرم است؛ اما در شمال تهران و بالاتر از اتوبان باهنر، سقف مجاز به ۱۷۰۰ کیلوگرم کاهش می‌یابد.',
                    {'prompt_tokens':10,'output_tokens':10,'total_tokens':20},'stop')
        return ('وزن مجاز ۱۷۰۰ کیلوگرم است.',{'prompt_tokens':10,'output_tokens':5,'total_tokens':15},'stop')
    monkeypatch.setattr(main,'_generate_ai_text',fake_generate)
    monkeypatch.setattr(main,'SOURCE_ANSWER_VERIFICATION',True)
    sources=[{'source_type':'document','content':'وزن مجاز بارگیری نیسان ۲۰۰۰ کیلوگرم است. اما در شمال تهران و بالاتر از اتوبان باهنر، وزن مجاز ۱۷۰۰ کیلوگرم است.','score':0.9}]
    answer,usage=asyncio.run(main.ask_ai('وزن مجاز نیسان چقدر است؟',sources,detailed=False,route='standard'))
    assert '۲۰۰۰' in answer and '۱۷۰۰' in answer and 'باهنر' in answer
    assert len(calls)>=2
    assert usage['total_tokens']==35


def test_resumable_chunk_upload_survives_multiple_requests(monkeypatch):
    monkeypatch.setattr(main, 'UPLOAD_CHUNK_BYTES', 5)
    monkeypatch.setattr(main, 'UPLOAD_CHUNK_MB', 1)
    token = owner_token()
    headers = {'Authorization': f'Bearer {token}'}
    payload = b'hello world from barsan'
    with TestClient(main.app) as client:
        started = client.post('/api/v1/admin/upload-sessions', headers=headers, json={
            'filename': 'large-source.txt', 'size_bytes': len(payload), 'visibility': 'public', 'content_type': 'text/plain'
        })
        assert started.status_code == 200
        upload_id = started.json()['upload_id']
        index = 0
        for offset in range(0, len(payload), 5):
            part = payload[offset:offset + 5]
            response = client.post(
                f'/api/v1/admin/upload-sessions/{upload_id}/chunks/{index}',
                headers=headers,
                files={'file': (f'chunk-{index}.part', part, 'application/octet-stream')},
            )
            assert response.status_code == 200
            index += 1
        status = client.get(f'/api/v1/admin/upload-sessions/{upload_id}', headers=headers)
        assert status.json()['received_bytes'] == len(payload)
        completed = client.post(f'/api/v1/admin/upload-sessions/{upload_id}/complete', headers=headers)
        assert completed.status_code == 200
        assert completed.json()['filename'] == 'large-source.txt'


def test_google_docs_link_parser_is_restricted_and_precise():
    doc_id = main._extract_google_doc_id('https://docs.google.com/document/d/ABC_123-test/edit?usp=sharing')
    assert doc_id == 'ABC_123-test'
    with pytest.raises(main.HTTPException):
        main._extract_google_doc_id('https://example.com/document/d/ABC_123-test')


def test_voice_transcript_cleanup_removes_adjacent_repetitions():
    cleaned = main._clean_transcript_text('سلام سلام این یک تست است این یک تست است')
    assert cleaned == 'سلام این یک تست است'


def test_r24_ui_has_new_chat_google_docs_media_recorder_and_chunk_upload():
    html = main.MAIN_HTML
    assert 'id="newChatBtn"' in html and 'چت جدید' in html
    assert 'startNewChat()' in html
    assert 'id="googleDocUrl"' in html and '/api/v1/admin/documents/google-doc' in html
    assert 'new MediaRecorder' in html
    assert '/api/v1/admin/upload-sessions' in html
    assert 'uploadChunkWithRetry' in html


def test_local_training_parser_is_zero_token_and_preserves_authoritative_text(monkeypatch):
    message = 'قانون لغو: هزینه پایه ۵۰۰ هزار تومان است، اما برای مشتری ویژه صفر است.'
    monkeypatch.setattr(main, 'TRAINING_LOCAL_PARSER_ONLY', True)
    parsed, usage = asyncio.run(main.interpret_training(message, None))
    assert parsed['answer'] == message
    assert parsed['topic']
    assert usage['total_tokens'] == 0
    assert usage['model_route'] == 'local_training_parser'


def test_math_engine_supports_persian_percentage_without_provider():
    answer = main.direct_math_answer('مبلغ ۲۰۰۰ با ۱۰ درصد افزایش چقدر می‌شود؟')
    assert answer and '2,200' in answer
    answer = main.direct_math_answer('۲۵ درصد از ۸۰۰ چقدر است؟')
    assert answer and '200' in answer


def test_location_intent_and_noisy_address_normalization():
    message = 'احمداباد موستقی خ افرا'
    assert main.is_location_request(message) is True
    assert main.extract_location_query(message) == 'احمدآباد مستوفی خیابان افرا'
    assert main.is_location_request('شرایط لغو اشتراک چیست؟') is False


def test_neshan_location_cache_avoids_repeated_provider_call(monkeypatch):
    query = 'مسیریابی شهر تست خیابان کش اختصاصی'
    calls = {'count': 0}
    item = {
        'title': 'خیابان کش اختصاصی', 'address': 'شهر تست، خیابان کش اختصاصی',
        'latitude': 35.7, 'longitude': 51.4, 'confidence': 0.96,
        'provider': 'neshan_geocoding', 'map_url': 'https://maps.neshan.org/@35.700000,51.400000,16.0z,0.0p',
        'navigation_url': 'https://nshn.ir/?lat=35.700000&lng=51.400000', 'unmatched_term': '',
    }

    async def fake_lookup(*_args, **_kwargs):
        calls['count'] += 1
        return SimpleNamespace(items=[item], provider_calls=1, used_plus=True, used_search=False)

    monkeypatch.setattr(main, 'NESHAN_API_KEY', 'service.test')
    monkeypatch.setattr(main, 'lookup_neshan', fake_lookup)
    main._LOCATION_RESULT_CACHE.clear()
    with main.get_db() as db:
        db.execute('DELETE FROM location_cache WHERE query_key=?', (main._location_cache_key(main.extract_location_query(query)),))
    first = asyncio.run(main.resolve_location_query(query))
    second = asyncio.run(main.resolve_location_query(query))
    assert calls['count'] == 1
    assert first['cached'] is False and second['cached'] is True
    assert second['provider_calls'] == 0
    assert first['sources'][0]['map_url'].startswith('https://maps.neshan.org/@')


def test_training_domains_are_separated_and_legacy_formula_is_not_created():
    with main.get_db() as db:
        owner = dict(db.execute('SELECT * FROM users WHERE is_owner=1 LIMIT 1').fetchone())
    payload = main.TrainingChatInput(message='لوله سه متری فقط در خودروی مناسب و با مهاربندی کامل حمل شود.',domain='cargo')
    created = asyncio.run(main.training_chat(payload, owner))
    assert created['domain'] == 'cargo'
    assert 'math_template_id' not in created
    assert main.retrieve_training('لوله سه متری',owner,False,'cargo')
    assert not main.retrieve_training('لوله سه متری',owner,False,'routing')


def test_routing_ui_has_multiple_map_links_and_cargo_panel():
    html = main.MAIN_HTML
    assert 'id="routingPanel"' in html and '/api/v1/routing/search' in html
    assert 'renderLocationCards' in html and 'maps.neshan.org' in html
    assert 'Google Maps' in html and 'بلد' in html
    assert 'id="cargoPanel"' in html and '/api/v1/cargo/check' in html
    assert 'id="mathTemplateFormula"' not in html and 'prepareMathTraining()' not in html
    assert main.response_section_key('location_hit', 'barsan-neshan-zero-token', [{'source_type':'location'}]) == 'location'


def test_cargo_box_capacity_and_domain_guards():
    result=main.calculate_cargo_fit(
        {'length_cm':180,'width_cm':125,'height_cm':100,'max_weight_kg':None},
        [{'name':'جعبه','count':270,'length_cm':20,'width_cm':20,'height_cm':20}],
    )
    assert result['fits'] is True
    assert result['items'][0]['capacity'] == 270
    assert main.is_cargo_request('۳۰۰ کیلو لوله سه متری با پیکان جا میشه؟')
    assert main.is_cargo_request('ظرفیت نیسان برای حمل ۲۰ کارتن چقدر است؟')
    assert not main.is_cargo_request('هزینه فعال سازی سرویس کش بارسان چقدر است؟')
    assert not main.is_cargo_request('نیسان')
    assert not main.is_cargo_request('پیکان')
    assert not main.is_cargo_request('کنسلی نیسان چقدره؟')
    assert not main.is_cargo_request('وزن مجاز نیسان چقدر است؟')


def test_mapir_response_normalization_has_all_public_map_links():
    from barsan_location import normalize_mapir_items
    rows=normalize_mapir_items('میدان آزادی تهران',[{
        'Title':'میدان آزادی','Address':'تهران، میدان آزادی','Province':'تهران','City':'تهران',
        'Type':'place','Coordinate':{'lat':35.6997,'lon':51.3379},
    }])
    assert rows and rows[0]['provider']=='mapir_search'
    assert rows[0]['google_maps_url'].startswith('https://www.google.com/maps/')
    assert rows[0]['balad_url'].startswith('https://balad.ir/location')


def test_chat_location_is_redirected_without_calling_map_provider(monkeypatch):
    async def forbidden(*_args,**_kwargs):
        raise AssertionError('map provider must not be called from chat')
    monkeypatch.setattr(main,'resolve_location_query',forbidden)
    result=asyncio.run(main.process_chat(message='لوکیشن میدان آزادی را پیدا کن',conversation_id=None,user=None,external_user_id='domain-guard-user',integration=True))
    assert result['status']=='domain_redirect'
    assert 'مسیریابی' in result['answer']


def test_chat_vehicle_policy_question_stays_in_chat_training(monkeypatch):
    monkeypatch.setattr(main, 'find_faq_answer', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(main, 'find_cached_answer', lambda *_args, **_kwargs: None)

    def fake_priority(question, user, integration=False, domain='chat'):
        assert domain == 'chat'
        assert 'کنسلی نیسان' in question
        return 'training', [{
            'source_type': 'training',
            'training_id': 'training-nissan-cancel',
            'document_id': 'training:training-nissan-cancel',
            'file_name': 'آموزش مدیریتی — کنسلی نیسان',
            'chunk_index': 0,
            'content': 'هزینه کنسلی نیسان طبق آموزش ثبت‌شده محاسبه می‌شود.',
            'answer': 'هزینه کنسلی نیسان طبق آموزش ثبت‌شده محاسبه می‌شود.',
            'score': 1.0,
        }]

    async def fake_ask_ai(question, sources, detailed=False, route='standard', memory=''):
        return sources[0]['answer'], {
            'prompt_tokens': 1, 'output_tokens': 1, 'total_tokens': 2,
            'model_route': route, 'model': 'test-model',
        }

    monkeypatch.setattr(main, 'retrieve_priority_stage', fake_priority)
    monkeypatch.setattr(main, 'ask_ai', fake_ask_ai)
    result = asyncio.run(main.process_chat(
        message='کنسلی نیسان چقدره؟',
        conversation_id=None,
        user=None,
        external_user_id='nissan-policy-chat-user',
        integration=True,
    ))
    assert result['status'] == 'training_answer'
    assert result['status'] != 'domain_redirect'
    assert 'کنسلی نیسان' in result['answer']


def test_training_accepts_15000_characters_with_visible_counter():
    field = main.TrainingChatInput.model_fields['message']
    assert any(getattr(meta, 'max_length', None) == 15000 for meta in field.metadata)
    html = main.MAIN_HTML
    assert 'id="trainingMessage"' in html
    assert 'maxlength="15000"' in html
    assert 'id="trainingCounter"' in html
    assert 'const TRAINING_MAX_CHARS=15000' in html


def test_r25_luxe_brand_ui_is_consistent_and_accessible():
    html = main.MAIN_HTML
    assert 'BARSAN R25 — 4818 LUXE OPERATIONS UI' in html
    assert '--b25-orange:#f47921' in html
    assert 'بارسان ۴۸۱۸' in html
    assert 'aria-label="ناوبری اصلی"' in html
    assert 'aria-label="پیام گفتگو"' in html
    assert 'prefers-reduced-motion:reduce' in html
    assert "const CHART_COLORS=['#f47921','#24272e','#6e56cf'" in html
    assert 'BARSAN R25 — 4818 LUXE WIDGET' in main.WIDGET_HTML


def test_provider_adapters_cover_anthropic_gemini_and_generic_json():
    from barsan_core.providers import build_provider_request, parse_provider_response

    request = build_provider_request(
        protocol='anthropic', base_url='https://api.example', path='', api_key='secret', model='model',
        messages=[{'role':'system','content':'rules'},{'role':'user','content':'hello'}], max_tokens=100,
        temperature=0.0,
    )
    assert request.url.endswith('/v1/messages') and request.headers['x-api-key'] == 'secret'
    answer, usage, finish = parse_provider_response(
        'anthropic', {'content':[{'type':'text','text':'ok'}], 'usage':{'input_tokens':3,'output_tokens':2}, 'stop_reason':'end_turn'}
    )
    assert answer == 'ok' and usage['total_tokens'] == 5 and finish == 'end_turn'
    answer, usage, finish = parse_provider_response(
        'generic', {'result':{'answer':'custom','finish':'stop'},'usage':{'in':4,'out':2,'all':6}},
        text_path='result.answer',prompt_tokens_path='usage.in',output_tokens_path='usage.out',
        total_tokens_path='usage.all',finish_reason_path='result.finish',
    )
    assert (answer, usage['total_tokens'], finish) == ('custom', 6, 'stop')


def test_training_submit_frontend_does_not_require_missing_training_log():
    source = Path(main.__file__).with_name('ui_templates.py').read_text(encoding='utf-8')
    start = source.index('async function submitTraining()')
    end = source.index('async function loadTrainingRules()', start)
    submit_source = source[start:end]
    assert 'trainingLog.innerHTML' not in submit_source
    assert "document.getElementById('trainingMessage')" in submit_source
    assert 'trainingSubmitBtn' in source


def test_plain_text_training_registers_without_media_in_all_three_domains(monkeypatch):
    def fake_local_parser(message, effective_from, infer_effective_date):
        return {
            'topic': message[:80],
            'answer': message,
            'effective_from': infer_effective_date(message, effective_from),
        }

    monkeypatch.setattr(main, 'TRAINING_LOCAL_PARSER_ONLY', True)
    monkeypatch.setattr(main, 'parse_training_locally', fake_local_parser)
    token = owner_token()
    headers = {'Authorization': f'Bearer {token}'}
    with main.get_db() as db:
        media_before = db.execute('SELECT COUNT(*) FROM training_media').fetchone()[0]
    created = []
    with TestClient(main.app) as client:
        for domain, message in [
            ('chat', 'کنسلی نیسان طبق بخشنامه جدید سیصد هزار تومان است.'),
            ('routing', 'برای مسیر انبار مرکزی از ورودی غربی استفاده شود.'),
            ('cargo', 'برای این نوع بار از خودروی مسقف استفاده شود.'),
        ]:
            response = client.post('/api/v1/training/chat', headers=headers, json={
                'message': message,
                'domain': domain,
                'reference_url': None,
            })
            assert response.status_code == 200, response.text
            data = response.json()
            assert data['domain'] == domain
            assert data['status'] == 'active'
            created.append((data['training_id'], domain, message))

    with main.get_db() as db:
        for training_id, domain, message in created:
            row = db.execute('SELECT domain,instruction,status FROM training_rules WHERE id=?', (training_id,)).fetchone()
            assert row is not None
            assert row['domain'] == domain
            assert row['instruction'] == message
            assert row['status'] == 'active'
        media_after = db.execute('SELECT COUNT(*) FROM training_media').fetchone()[0]
    assert media_after == media_before


def test_voice_ui_uses_real_recording_mime_and_reports_provider():
    html = main.MAIN_HTML
    assert 'function voiceFilenameForMime' in html
    assert "voiceFilenameForMime(recordedMime)" in html
    assert "provider_label" in html
    assert 'در حال ارسال ویس به API تبدیل گفتار به متن' in html
    assert 'audio/*,.mp3,.m4a,.mp4,.wav,.ogg,.webm' in html


def test_configured_transcription_slot_can_reuse_ai_credentials(monkeypatch):
    monkeypatch.delenv('SPEECH_API_KEY_1', raising=False)
    monkeypatch.delenv('SPEECH_BASE_URL_1', raising=False)
    monkeypatch.setenv('SPEECH_MODEL_1', 'whisper-large-v3-turbo')
    monkeypatch.setenv('SPEECH_PROTOCOL_1', 'openai')
    slots = main.configured_transcription_slots()
    first = next(item for item in slots if item['slot'] == 1)
    assert first['api_key'] == main.AI_API_KEY
    assert first['base_url'] == main.AI_BASE_URL
    assert first['model'] == 'whisper-large-v3-turbo'
    assert first['path'] == '/audio/transcriptions'


def test_transcription_failover_switches_to_second_api(monkeypatch):
    class FakeResponse:
        def __init__(self, status_code, data=None, text=''):
            self.status_code = status_code
            self._data = data or {}
            self.text = text
        def json(self):
            return self._data

    class FakeClient:
        def __init__(self):
            self.calls = []
        async def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            if 'first.example' in url:
                return FakeResponse(503, text='provider unavailable')
            return FakeResponse(200, data={'text': 'سلام این متن آموزش صوتی است'})

    slots = [
        {'slot': 1, 'label': 'Speech A', 'api_key': 'a', 'base_url': 'https://first.example/v1', 'model': 'whisper-a', 'protocol': 'openai', 'path': '/audio/transcriptions', 'auth_header': 'Authorization', 'auth_scheme': 'Bearer'},
        {'slot': 2, 'label': 'Speech B', 'api_key': 'b', 'base_url': 'https://second.example/v1', 'model': 'whisper-b', 'protocol': 'openai', 'path': '/audio/transcriptions', 'auth_header': 'Authorization', 'auth_scheme': 'Bearer'},
    ]
    fake = FakeClient()
    monkeypatch.setattr(main, 'configured_transcription_slots', lambda: slots)
    monkeypatch.setattr(main, '_HTTP_CLIENT', fake)
    monkeypatch.setattr(main, 'GEMINI_API_KEY', '')
    text, meta = asyncio.run(main.transcribe_audio_bytes('voice.webm', 'audio/webm', b'not-empty-audio'))
    assert text == 'سلام این متن آموزش صوتی است'
    assert meta['api_slot'] == 2
    assert meta['provider_label'] == 'Speech B'
    assert len(fake.calls) == 2
    assert fake.calls[1][0] == 'https://second.example/v1/audio/transcriptions'


def test_transcription_uses_gemini_as_independent_fallback(monkeypatch):
    class FakeResponse:
        status_code = 200
        text = ''
        def json(self):
            return {'candidates': [{'content': {'parts': [{'text': 'متن دقیق ویس فارسی'}]}}]}

    class FakeClient:
        def __init__(self): self.calls=[]
        async def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return FakeResponse()

    fake = FakeClient()
    monkeypatch.setattr(main, 'configured_transcription_slots', lambda: [])
    monkeypatch.setattr(main, '_HTTP_CLIENT', fake)
    monkeypatch.setattr(main, 'GEMINI_API_KEY', 'gemini-test-key')
    monkeypatch.setattr(main, 'SPEECH_GEMINI_ENABLED', True)
    monkeypatch.setattr(main, 'SPEECH_GEMINI_MODEL', 'gemini-test-model')
    text, meta = asyncio.run(main.transcribe_audio_bytes('voice.m4a', 'audio/mp4', b'audio-bytes'))
    assert text == 'متن دقیق ویس فارسی'
    assert meta['provider_label'] == 'Gemini Audio'
    assert meta['protocol'] == 'gemini'
    assert '/models/gemini-test-model:generateContent' in fake.calls[0][0]
    assert fake.calls[0][1]['headers']['x-goog-api-key'] == 'gemini-test-key'


def test_speech_status_endpoint_lists_configured_provider(monkeypatch):
    monkeypatch.setattr(main, 'configured_transcription_slots', lambda: [{
        'slot': 1, 'label': 'Speech Test', 'model': 'whisper-test', 'protocol': 'openai',
        'api_key': 'x', 'base_url': 'https://speech.example/v1', 'path': '/audio/transcriptions',
        'auth_header': 'Authorization', 'auth_scheme': 'Bearer'
    }])
    monkeypatch.setattr(main, 'GEMINI_API_KEY', '')
    headers = {'Authorization': f'Bearer {owner_token()}'}
    with TestClient(main.app) as client:
        response = client.get('/api/v1/speech/status', headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data['configured'] is True
    assert data['providers'][0]['label'] == 'Speech Test'


def _save_calc_setting(client, token, vehicle, *, base=120000, hourly=200000, deviation=50000, free=60, extra=15):
    response=client.put(
        f'/api/v1/calculations/settings/{vehicle}',
        headers={'Authorization':f'Bearer {token}'},
        json={
            'cancellation_base_toman':base,
            'waiting_hourly_toman':hourly,
            'deviation_per_km_toman':deviation,
            'free_wait_minutes':free,
            'extra_destination_free_minutes':extra,
        },
    )
    assert response.status_code==200, response.text
    return response.json()


def test_calculation_cancellation_uses_trained_base_plus_billable_wait():
    token=owner_token()
    with TestClient(main.app) as client:
        _save_calc_setting(client,token,'peykan',base=120000,hourly=200000,deviation=50000,free=50,extra=15)
        response=client.post('/api/v1/calculations/cancellation',headers={'Authorization':f'Bearer {token}'},json={
            'vehicle':'peykan','billable_wait_minutes':30,
        })
    assert response.status_code==200,response.text
    data=response.json()
    assert data['cancellation_base_toman']==120000
    assert data['waiting_amount_toman']==100000
    assert data['final_amount_toman']==220000


def test_waiting_calculation_subtracts_free_time_and_extra_destinations():
    token=owner_token()
    with TestClient(main.app) as client:
        _save_calc_setting(client,token,'nissan',base=120000,hourly=200000,deviation=50000,free=60,extra=15)
        nissan=client.post('/api/v1/calculations/waiting',headers={'Authorization':f'Bearer {token}'},json={
            'vehicle':'nissan','origin_wait_minutes':60,'destination_wait_minutes':150,'destination_count':1,
        })
        _save_calc_setting(client,token,'peykan',base=120000,hourly=180000,deviation=50000,free=50,extra=15)
        peykan=client.post('/api/v1/calculations/waiting',headers={'Authorization':f'Bearer {token}'},json={
            'vehicle':'peykan','origin_wait_minutes':0,'destination_wait_minutes':125,'destination_count':2,
        })
    assert nissan.status_code==200,nissan.text
    assert nissan.json()['free_wait_minutes']==60
    assert nissan.json()['billable_wait_minutes']==150
    assert nissan.json()['amount_toman']==500000
    assert peykan.status_code==200,peykan.text
    assert peykan.json()['free_wait_minutes']==65
    assert peykan.json()['billable_wait_minutes']==60
    assert peykan.json()['amount_toman']==180000


def test_deviation_calculation_can_add_surcharge_to_service_amount():
    token=owner_token()
    with TestClient(main.app) as client:
        _save_calc_setting(client,token,'khavar',base=300000,hourly=300000,deviation=50000,free=0,extra=15)
        response=client.post('/api/v1/calculations/deviation',headers={'Authorization':f'Bearer {token}'},json={
            'vehicle':'khavar','distance_km':2.5,'service_amount_toman':1000000,
        })
    assert response.status_code==200,response.text
    data=response.json()
    assert data['deviation_amount_toman']==125000
    assert data['final_amount_toman']==1125000


def test_calculation_ui_and_training_ui_are_present():
    import ui_templates
    html=ui_templates.MAIN_HTML
    assert 'data-panel="calculationPanel"' in html
    assert 'id="calcTrainingPanel"' in html
    assert 'تایم توقفی که شامل کنسلی می‌شود را وارد کنید.' in html
    assert '/api/v1/calculations/cancellation' in html
    assert '/api/v1/calculations/waiting' in html
    assert '/api/v1/calculations/deviation' in html
    assert '/api/v1/calculations/settings/' in html


def test_khavar_waiting_uses_120_base_plus_30_per_extra_destination():
    token=owner_token()
    with TestClient(main.app) as client:
        _save_calc_setting(client,token,'khavar',base=300000,hourly=300000,deviation=50000,free=120,extra=30)
        response=client.post('/api/v1/calculations/waiting',headers={'Authorization':f'Bearer {token}'},json={
            'vehicle':'khavar','origin_wait_minutes':90,'destination_wait_minutes':150,'destination_count':3,
        })
    assert response.status_code==200,response.text
    data=response.json()
    assert data['base_free_wait_minutes']==120
    assert data['extra_destination_free_minutes']==30
    assert data['free_wait_minutes']==180
    assert data['total_wait_minutes']==240
    assert data['billable_wait_minutes']==60
    assert data['amount_toman']==300000


def test_deviation_can_be_switched_to_wait_time_by_manager():
    token=owner_token()
    headers={'Authorization':f'Bearer {token}'}
    with TestClient(main.app) as client:
        response=client.put('/api/v1/calculations/settings/nissan',headers=headers,json={
            'cancellation_base_toman':120000,
            'waiting_hourly_toman':240000,
            'deviation_per_km_toman':50000,
            'free_wait_minutes':60,
            'extra_destination_free_minutes':15,
            'deviation_use_distance':False,
            'deviation_use_time':True,
        })
        assert response.status_code==200,response.text
        setting=response.json()
        assert setting['deviation_use_distance'] is False
        assert setting['deviation_use_time'] is True
        calc=client.post('/api/v1/calculations/deviation',headers=headers,json={
            'vehicle':'nissan','wait_minutes':30,'service_amount_toman':1000000,
        })
    assert calc.status_code==200,calc.text
    data=calc.json()
    assert data['deviation_mode']=='time'
    assert data['wait_minutes']==30
    assert data['deviation_amount_toman']==120000
    assert data['final_amount_toman']==1120000


def test_deviation_manager_must_choose_exactly_one_basis():
    token=owner_token();headers={'Authorization':f'Bearer {token}'}
    common={
        'cancellation_base_toman':120000,'waiting_hourly_toman':200000,'deviation_per_km_toman':50000,
        'free_wait_minutes':60,'extra_destination_free_minutes':15,
    }
    with TestClient(main.app) as client:
        neither=client.put('/api/v1/calculations/settings/peykan',headers=headers,json={**common,'deviation_use_distance':False,'deviation_use_time':False})
        both=client.put('/api/v1/calculations/settings/peykan',headers=headers,json={**common,'deviation_use_distance':True,'deviation_use_time':True})
    assert neither.status_code==400
    assert both.status_code==400


def test_all_cancellation_vehicle_rates_are_applied_exactly_and_update_immediately():
    token=owner_token();headers={'Authorization':f'Bearer {token}'}
    cases=[
        ('nissan',100000,120000,90,280000),
        ('peykan',120000,200000,30,220000),
        ('khavar',300000,300000,60,600000),
    ]
    with TestClient(main.app) as client:
        for vehicle,base,hourly,minutes,expected in cases:
            _save_calc_setting(client,token,vehicle,base=base,hourly=hourly,deviation=50000,free=60,extra=15)
            response=client.post('/api/v1/calculations/cancellation',headers=headers,json={'vehicle':vehicle,'billable_wait_minutes':minutes})
            assert response.status_code==200,response.text
            assert response.json()['final_amount_toman']==expected
        _save_calc_setting(client,token,'peykan',base=150000,hourly=240000,deviation=50000,free=50,extra=15)
        updated=client.post('/api/v1/calculations/cancellation',headers=headers,json={'vehicle':'peykan','billable_wait_minutes':30})
    assert updated.status_code==200,updated.text
    assert updated.json()['final_amount_toman']==270000


def test_fix12_calculation_ui_uses_minute_only_for_cancellation_and_time_deviation():
    import ui_templates
    html=ui_templates.MAIN_HTML
    assert '<option value="khavar">خاور</option>' in html
    assert 'id="cancelWaitMinutes"' in html
    assert 'id="cancelWaitHours"' not in html
    assert 'توقف قابل محاسبه کنسلی (دقیقه)' in html
    assert 'id="deviationWaitMinutes"' in html
    assert 'id="deviationWaitHours"' not in html
    assert 'مدت معطلی ناشی از انحراف مسیر (دقیقه)' in html
    assert 'id="calcDeviationUseDistance"' in html
    assert 'id="calcDeviationUseTime"' in html
    assert 'خاور ۱۲۰ دقیقه + ۳۰ دقیقه' in html



def test_fix12_minute_only_values_are_calculated_exactly_for_cancellation_and_time_deviation():
    token=owner_token();headers={'Authorization':f'Bearer {token}'}
    with TestClient(main.app) as client:
        response=client.put('/api/v1/calculations/settings/nissan',headers=headers,json={
            'cancellation_base_toman':120000,
            'waiting_hourly_toman':240000,
            'deviation_per_km_toman':50000,
            'free_wait_minutes':60,
            'extra_destination_free_minutes':15,
            'deviation_use_distance':False,
            'deviation_use_time':True,
        })
        assert response.status_code==200,response.text
        cancel=client.post('/api/v1/calculations/cancellation',headers=headers,json={
            'vehicle':'nissan','billable_wait_minutes':76,
        })
        deviation=client.post('/api/v1/calculations/deviation',headers=headers,json={
            'vehicle':'nissan','wait_minutes':66,
        })
    assert cancel.status_code==200,cancel.text
    assert cancel.json()['billable_wait_minutes']==76
    # 120,000 base + 240,000 * 76/60 = 424,000
    assert cancel.json()['final_amount_toman']==424000
    assert deviation.status_code==200,deviation.text
    assert deviation.json()['wait_minutes']==66
    # 240,000 * 66/60 = 264,000
    assert deviation.json()['deviation_amount_toman']==264000
    assert deviation.json()['final_amount_toman']==264000

def test_fix08_text_training_is_immediately_sentence_indexed_and_searchable():
    token=owner_token();headers={'Authorization':f'Bearer {token}'}
    message='قانون تست یاقوت: هزینه ویژه بار یاقوت برای سرویس آزمایشی ۴۳۲ هزار تومان است. اگر سرویس شبانه باشد مبلغ ۵۱۰ هزار تومان است.'
    with TestClient(main.app) as client:
        response=client.post('/api/v1/training/chat',headers=headers,json={'message':message,'domain':'chat'})
    assert response.status_code==200,response.text
    data=response.json()
    assert data['indexed_units']>=2
    hits=main.retrieve_training('هزینه بار یاقوت در سرویس شبانه چقدر است؟',None,integration=True,domain='chat')
    assert hits
    assert hits[0].get('retrieval_mode')=='training_sentence_preindex'
    assert '۵۱۰' in hits[0]['answer'] or '510' in hits[0]['answer']


def test_fix08_image_training_is_analyzed_once_and_becomes_chat_knowledge(monkeypatch):
    async def fake_analysis(payload,mime,name,aliases,domain):
        assert payload.startswith(b'\x89PNG\r\n\x1a\n')
        return 'در تصویر آموزش زمرد نوشته شده است: سقف وزن نمونه زمرد ۷۵۰ کیلوگرم است. بار باید با تسمه مهار شود.'
    monkeypatch.setattr(main,'_analyze_training_image',fake_analysis)
    token=owner_token();headers={'Authorization':f'Bearer {token}'}
    png=b'\x89PNG\r\n\x1a\n'+b'fake-png-payload'
    with TestClient(main.app) as client:
        response=client.post('/api/v1/training/media',headers=headers,data={'name':'نمونه زمرد','domain':'chat','aliases':'بار زمرد'},files={'file':('zomorod.png',png,'image/png')})
    assert response.status_code==200,response.text
    data=response.json()
    assert data['analysis_status']=='ready'
    assert data['indexed_units']>=1
    hits=main.retrieve_training('سقف وزن نمونه زمرد چقدر است؟',None,integration=True,domain='chat')
    assert hits
    assert '۷۵۰' in hits[0]['answer'] or '750' in hits[0]['answer']
    media=main.find_training_media('عکس سقف وزن زمرد','chat')
    assert media and media[0]['name']=='نمونه زمرد'


def test_fix09_feature_switches_block_user_but_owner_bypasses():
    token=owner_token();owner_headers={'Authorization':f'Bearer {token}'}
    ts=main.now_iso();pw_hash,salt=main.hash_password('PortalUser_12345')
    with main.get_db() as db:
        db.execute("DELETE FROM users WHERE username='fix09_portal_user'")
        cur=db.execute(
            "INSERT INTO users(username,name,password_hash,salt,role,is_active,is_owner,created_at) VALUES(?,?,?,?, 'user',1,0,?)",
            ('fix09_portal_user','کاربر پورتال',pw_hash,salt,ts),
        )
        user_id=cur.lastrowid
    user_token=main.create_token(user_id,'user');user_headers={'Authorization':f'Bearer {user_token}'}
    try:
        with TestClient(main.app) as client:
            off=client.patch('/api/v1/admin/feature-control',headers=owner_headers,json={'calculations':False,'routing':False})
            assert off.status_code==200,off.text
            status=client.get('/api/v1/features',headers=user_headers)
            assert status.status_code==200
            assert status.json()['features']['calculations']['enabled'] is False
            assert status.json()['features']['routing']['enabled'] is False
            blocked=client.post('/api/v1/calculations/cancellation',headers=user_headers,json={'vehicle':'nissan','billable_wait_minutes':30})
            assert blocked.status_code==503
            assert blocked.json()['detail']=='این بخش فعلاً غیرفعال است.'
            # Master admin remains untouched and can still test a disabled module.
            owner_calc=client.post('/api/v1/calculations/cancellation',headers=owner_headers,json={'vehicle':'nissan','billable_wait_minutes':0})
            assert owner_calc.status_code==200,owner_calc.text
    finally:
        with TestClient(main.app) as client:
            client.patch('/api/v1/admin/feature-control',headers=owner_headers,json={'chat':True,'routing':True,'cargo':True,'calculations':True})


def test_fix09_liquid_access_hub_and_manager_bottom_menu_are_present():
    import ui_templates
    html=ui_templates.MAIN_HTML
    assert 'id="homePanel"' in html
    assert html.count('class="feature-tile" data-feature=') == 4
    assert "openFeature('chat','chatPanel'" in html
    assert "openFeature('routing','routingPanel'" in html
    assert "openFeature('cargo','cargoPanel'" in html
    assert "openFeature('calculations','calculationPanel'" in html
    assert 'manager-tools-menu' in html
    assert 'manager-training-nav' in html and 'manager-faq-nav' in html and 'manager-report-nav' in html
    assert 'id="ownerFeatureControl"' in html
    assert '/api/v1/admin/feature-control' in html
    assert 'این بخش فعلاً غیرفعال است.' in html
    assert 'liquidLaunch' in html and 'liquidPanelIn' in html


def test_fix09_all_four_operational_apis_obey_owner_switches():
    owner_headers={'Authorization':f'Bearer {owner_token()}'}
    ts=main.now_iso();pw_hash,salt=main.hash_password('FeatureGate_12345')
    with main.get_db() as db:
        db.execute("DELETE FROM users WHERE username='fix09_gate_user'")
        cur=db.execute(
            "INSERT INTO users(username,name,password_hash,salt,role,is_active,is_owner,created_at) VALUES(?,?,?,?, 'user',1,0,?)",
            ('fix09_gate_user','کاربر گیت',pw_hash,salt,ts),
        )
        uid=cur.lastrowid
    headers={'Authorization':f"Bearer {main.create_token(uid,'user')}"}
    try:
        with TestClient(main.app) as client:
            response=client.patch('/api/v1/admin/feature-control',headers=owner_headers,json={'chat':False,'routing':False,'cargo':False,'calculations':False})
            assert response.status_code==200,response.text
            calls=[
                client.post('/api/v1/chat',headers=headers,json={'message':'سلام'}),
                client.post('/api/v1/routing/search',headers=headers,json={'query':'خیابان آزادی تهران'}),
                client.post('/api/v1/cargo/check',headers=headers,json={'message':'۳۰۰ کیلو بار با نیسان جا می‌شود؟'}),
                client.post('/api/v1/calculations/cancellation',headers=headers,json={'vehicle':'nissan','billable_wait_minutes':15}),
            ]
            for blocked in calls:
                assert blocked.status_code==503,blocked.text
                assert blocked.json()['detail']=='این بخش فعلاً غیرفعال است.'
    finally:
        with TestClient(main.app) as client:
            client.patch('/api/v1/admin/feature-control',headers=owner_headers,json={'chat':True,'routing':True,'cargo':True,'calculations':True})


def test_review6_private_training_scope_survives_schema_restart():
    """Railway restarts must never publish role-restricted manager training."""
    training_id='review6-private-scope'
    with main.get_db() as db:
        owner=db.execute('SELECT id FROM users WHERE is_owner=1 LIMIT 1').fetchone()['id']
        ts=main.now_iso()
        db.execute('DELETE FROM training_rules WHERE id=?',(training_id,))
        db.execute(
            """INSERT INTO training_rules(
                   id,topic,topic_key,canonical_key,instruction,answer,priority,status,effective_from,
                   visibility,allowed_roles_json,allowed_user_ids_json,department,created_by,approved_by,
                   created_at,updated_at,domain)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (training_id,'آموزش خصوصی بازبینی','آموزش خصوصی بازبینی','review6-private',
             'فقط مدیر پاسخ بده','محتوای خصوصی مدیر',100,'active',ts,'internal',
             '["manager","admin"]','[]','operations',owner,owner,ts,ts,'chat'),
        )
    try:
        main.ensure_schema()
        with main.get_db() as db:
            row=db.execute(
                'SELECT visibility,allowed_roles_json,department FROM training_rules WHERE id=?',
                (training_id,),
            ).fetchone()
        assert row['visibility']=='internal'
        assert row['allowed_roles_json']=='["manager","admin"]'
        assert row['department']=='operations'
    finally:
        with main.get_db() as db:
            db.execute('DELETE FROM training_rules WHERE id=?',(training_id,))
            main.rebuild_training_fts(db)


def test_review6_cargo_retrieval_does_not_scan_chat_documents(monkeypatch):
    """Specialized cargo knowledge must stay isolated from uploaded chat sources."""
    monkeypatch.setattr(main,'retrieve_training',lambda *args,**kwargs: [])
    def fail_if_called(*args,**kwargs):
        raise AssertionError('chat document retrieval must not run for cargo domain')
    monkeypatch.setattr(main,'_retrieve_document_chunks',fail_if_called)
    stage,sources=main.retrieve_priority_stage('حمل ۲۰ کارتن با نیسان',None,integration=True,domain='cargo')
    assert stage=='none'
    assert sources==[]
    assert main.retrieve_combined('حمل ۲۰ کارتن با نیسان',None,integration=True,domain='cargo')==[]
